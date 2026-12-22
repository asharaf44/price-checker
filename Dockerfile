FROM public.ecr.aws/lambda/python:3.13

COPY . ${LAMBDA_TASK_ROOT}
# Lambda runs as an ordinary user, but COPY keeps the build machine's permissions, which may be stricter.
RUN chmod -R a+rX ${LAMBDA_TASK_ROOT}

# Install the package and its dependencies
RUN pip install -e .

CMD [ "price_checker.app.handler" ]