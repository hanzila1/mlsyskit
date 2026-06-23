"""
mlsyskit — local-first LLM development toolkit.

Track prompts, responses, costs, and latency locally.
Monitor quality. Evaluate responses. No cloud required.

Quick start
-----------
    from mlsyskit.llm import Tracker

    tracker = Tracker()

    with tracker.experiment("my_prompt_v2") as exp:
        exp.log_prompt("Answer this: {question}", inputs={"question": q})
        response = your_llm_client.call(...)
        exp.log_response(content=response.text, model="gpt-4o",
                         input_tokens=80, output_tokens=30)

    tracker.report(output="report.html")

Modules
-------
    mlsyskit.llm      — LLM experiment tracking, cost monitoring, eval
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
