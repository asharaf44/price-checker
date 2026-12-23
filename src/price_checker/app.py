import time
from concurrent.futures import ThreadPoolExecutor, wait

import boto3
from aws_lambda_powertools import Logger, Tracer
from aws_lambda_powertools.event_handler import LambdaFunctionUrlResolver, Response, content_types
from aws_lambda_powertools.event_handler.exceptions import BadRequestError
from aws_lambda_powertools.utilities.typing import LambdaContext
from pydantic import TypeAdapter, ValidationError

from price_checker.clients.anthropic_client import AnthropicClient
from price_checker.clients.prices_client import fetch_prices, fetch_quote, recent_moves, search_symbols
from price_checker.clients.reports_client import ReportsClient, chat_key
from price_checker.models import (
    Asking,
    FeedbackRequest,
    HistoryResponse,
    Level,
    PinsRequest,
    QuestionEvent,
    QuestionRequest,
    QuestionResponse,
    QuoteRequest,
    Report,
    SubmitRequest,
    SubmitResponse,
    Turn,
    WorkerEvent,
)
from price_checker.run_writer import RunWriter

logger = Logger()
tracer = Tracer()
app = LambdaFunctionUrlResolver()

# How long a finished report waits for its description.
ABOUT_WAIT_SECONDS = 10
# Lambda stops the worker after 5 minutes, so a question waiting longer than this won't be answered.
QUESTION_DEAD_AFTER_SECONDS = 6 * 60
ANSWER_FAILED = "Couldn't answer that. Please try again."

lambda_client = boto3.client("lambda")
anthropic_client = AnthropicClient()
reports = ReportsClient()
# Questions, feedback, quotes and pins share POST /api, the only path CloudFront routes to the Lambda.
api_request = TypeAdapter(SubmitRequest | QuestionRequest | FeedbackRequest | QuoteRequest | PinsRequest)


@app.post("/api")
def submit() -> Response:
    try:
        req = api_request.validate_json(app.current_event.body or "{}")
    except ValidationError:
        raise BadRequestError("invalid input")
    if isinstance(req, QuestionRequest):
        return ask(req)
    if isinstance(req, FeedbackRequest):
        logger.info("report feedback", extra=req.model_dump())
        return Response(status_code=204)
    if isinstance(req, QuoteRequest):
        quote = fetch_quote(req.quote)
        return Response(status_code=200, content_type=content_types.APPLICATION_JSON, body=quote.model_dump_json())
    if isinstance(req, PinsRequest):
        reports.put_pins(req.pins)
        return Response(status_code=204)

    # A ticker we've already reported on was resolved before, so skip the Opus lookup.
    query = req.ticker.upper()
    if reports.exists(query):
        ticker = query
    else:
        ticker = anthropic_client.resolve_ticker(req.ticker, search_symbols(req.ticker))
    if not ticker:
        raise BadRequestError(f"Couldn't find a stock ticker for '{req.ticker}'.")

    key = reports.key_for(ticker)
    reports.put(key, Report(status="PENDING", ticker=ticker, createdAt=int(time.time())))
    lambda_client.invoke(
        FunctionName=app.lambda_context.invoked_function_arn,
        InvocationType="Event",
        Payload=WorkerEvent(ticker=ticker, key=key, force=req.force).model_dump_json().encode(),
    )
    return Response(
        status_code=202,
        content_type=content_types.APPLICATION_JSON,
        body=SubmitResponse(path="/" + key).model_dump_json(),
    )


def report_context(path: str) -> str | None:
    """What a chat's report says, or None for a chat that isn't about one."""
    key = path.lstrip("/")
    if chat_key(key) == key:
        return None
    report = reports.get(key)
    text = report.explanation.model_dump_json() if report.explanation else report.report
    if not text:
        raise BadRequestError("That report isn't ready yet.")
    if len(report.prices) > 1:
        text += "\n\n" + recent_moves(report.prices)[0]
    if report.about:
        text += f"\n\nAbout {report.about.name}: {report.about.summary}"
    return text


def ask(req: QuestionRequest) -> Response:
    report_context(req.path)  # fails now if the report isn't ready
    key = req.path.lstrip("/")
    accepted = Response(
        status_code=202,
        content_type=content_types.APPLICATION_JSON,
        body=QuestionResponse(path="/" + chat_key(key)).model_dump_json(),
    )
    now = int(time.time())
    chat = reports.get_chat(key)
    waiting = chat.asking
    if waiting and not waiting.error and now - waiting.askedAt <= QUESTION_DEAD_AFTER_SECONDS:
        # Sent again, perhaps because the first reply got lost. It's already being answered.
        if waiting.question == req.question:
            return accepted
        raise BadRequestError("Still answering your last question. Try again in a moment.")
    chat.asking = Asking(question=req.question, askedAt=now)
    reports.put_chat(key, chat)
    try:
        lambda_client.invoke(
            FunctionName=app.lambda_context.invoked_function_arn,
            InvocationType="Event",
            Payload=QuestionEvent(path=req.path, level=req.level).model_dump_json().encode(),
        )
    except Exception:
        chat.asking.error = ANSWER_FAILED
        reports.put_chat(key, chat)
        raise
    return accepted


@app.get("/api")
def history() -> dict:
    return HistoryResponse(
        reports=reports.list_history(), pins=reports.get_pins(), chats=reports.list_chats()
    ).model_dump(mode="json")


@logger.inject_lambda_context
@tracer.capture_lambda_handler
def handler(event: dict, context: LambdaContext):
    if event.get("requestContext", {}).get("http"):
        return app.resolve(event, context)
    if "path" in event:
        return answer_handler(event)
    return worker_handler(event, context)


def answer_handler(event: dict) -> None:
    job = QuestionEvent.model_validate(event)
    key = job.path.lstrip("/")
    # Nothing else writes this file meanwhile: new questions are refused until this one is done.
    chat = reports.get_chat(key)
    asking = chat.asking

    def on_step(step: str) -> None:
        if step not in asking.progress:
            asking.progress.append(step)
            reports.put_chat(key, chat)

    try:
        answer = anthropic_client.answer(job.level, report_context(job.path), chat.turns, asking.question, on_step)
        chat.turns = [*chat.turns, Turn(question=asking.question, answer=answer)]
        chat.asking = None
    except Exception:
        logger.exception("answer failed")
        asking.error = ANSWER_FAILED
    reports.put_chat(key, chat)


def add_about(ticker: str, run: RunWriter, force: bool) -> None:
    # Best-effort: a report without a description is still useful.
    try:
        # Re-generate starts from scratch, which is also how to replace a wrong description.
        about = None if force else reports.get_about(ticker)
        if about:
            run.set_about(about)
            return
        about = anthropic_client.describe(ticker)
        if about:
            run.set_about(about)
            reports.put_about(ticker, about)
    except Exception:
        logger.exception("about failed", extra={"ticker": ticker})


def worker_handler(event: dict, context: LambdaContext) -> None:
    job = WorkerEvent.model_validate(event)
    run = RunWriter(reports, job.key, job.ticker)
    # Not a `with` block, which would wait for a stuck description however long it took.
    background = ThreadPoolExecutor(max_workers=1)
    about = background.submit(add_about, job.ticker, run, job.force)
    try:
        prior = None if job.force else reports.latest_completed(job.ticker)
        prices = fetch_prices(job.ticker)
        explanation = anthropic_client.generate_report(
            job.ticker, prior, lambda q: run.add_step(f"Searching: {q}"), prices
        )
        # Research once at the pro level, then rewrite it simpler in parallel; the facts stay the same.
        run.add_step("Writing the Beginner and Kid versions")
        simpler = [Level.BEGINNER, Level.KID]
        with ThreadPoolExecutor() as pool:
            versions = dict(zip(simpler, pool.map(lambda lvl: anthropic_client.simplify(explanation, lvl), simpler)))
        report = Report(
            status="COMPLETED",
            ticker=job.ticker,
            createdAt=int(time.time()),
            explanation=explanation,
            versions=versions,
            prices=prices,
            changesSince=prior[1] if prior else None,
        )
    except Exception as e:
        logger.exception("report generation failed")
        report = Report(status="FAILED", ticker=job.ticker, createdAt=int(time.time()), error=str(e))
    # Keep a few seconds back to save the report before Lambda stops us.
    seconds_left = context.get_remaining_time_in_millis() / 1000 - 5
    wait([about], timeout=max(0, min(ABOUT_WAIT_SECONDS, seconds_left)))
    background.shutdown(wait=False)
    run.finish(report)
