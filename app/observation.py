"""Локальные трассы API. Тексты диалогов и параметры функций не записываем."""
import os

from costs import TARIFFS
from shop_tools import ROOT


class Observer:
    def __init__(self, mode):
        os.environ["MLFLOW_ENABLE_ASYNC_TRACE_LOGGING"] = "false"
        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        import mlflow

        self.mlflow = mlflow
        uri = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
        mlflow.set_tracking_uri(uri)
        name = f"course-support-api-{mode}"
        client = mlflow.MlflowClient()
        exp = client.get_experiment_by_name(name)
        self.eid = exp.experiment_id if exp else client.create_experiment(
            name, artifact_location=(ROOT / "mlruns" / name).as_uri())

    def save(self, row, intervals, start, end):
        from mlflow.tracing.constant import SpanAttributeKey

        tags = {k: str(row[k]) for k in ("request_id", "version", "profile", "status", "model_id")}
        parent = self.mlflow.start_span_no_context(
            name="POST /ask", span_type="AGENT", experiment_id=self.eid,
            inputs={"request_id": row["request_id"]}, start_time_ns=start, tags=tags,
            attributes={"events": row["events"], "http_status": row["http_status"],
                        "commit": row["commit"], "prompt_sha256": row["prompt_sha256"]})
        try:
            for i, ((a, b, ok), call) in enumerate(zip(intervals, row["calls"], strict=True), 1):
                attrs = {"model": row["model_id"], "pricing": call["pricing"]}
                x, y = call["input_tokens"], call["output_tokens"]
                if x is not None and y is not None:
                    attrs[SpanAttributeKey.CHAT_USAGE] = dict(input_tokens=x, output_tokens=y, total_tokens=x+y)
                total = call["cost_usd"]
                if total is not None:
                    rate = TARIFFS[row["model_id"]]["usd_per_million"]["output"]
                    out = round(y * rate / 1e6, 9)
                    attrs[SpanAttributeKey.LLM_COST] = dict(input_cost=round(total-out, 9),
                                                           output_cost=out, total_cost=total)
                child = self.mlflow.start_span_no_context(
                    name=f"model.complete #{i}", span_type="LLM", parent_span=parent,
                    start_time_ns=a, attributes=attrs)
                child.end(end_time_ns=b, status="OK" if ok else "ERROR")
        finally:
            parent.end(end_time_ns=end, outputs={"outcome": row["outcome"]},
                       status="OK" if row["http_status"] == 200 else "ERROR")
        return parent.trace_id
