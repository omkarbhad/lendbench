FROM python:3.12-slim
WORKDIR /task
COPY . /task
RUN pip install --no-deps pytest
CMD ["bash", "run-tests.sh"]
