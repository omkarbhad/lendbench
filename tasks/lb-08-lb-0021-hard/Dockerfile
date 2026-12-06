FROM python:3.12-slim
WORKDIR /task
# agent-facing files only; tests/ and solution/ are never part of this image
COPY workspace/ /task/
ENV LB_WORKSPACE=/task LB_BATCH=/task/case LB_DB=/tmp/case.db \
    LB_SUBMISSIONS=/task/submissions.jsonl LB_LOG=/task/tool_log.jsonl
CMD ["bash"]
