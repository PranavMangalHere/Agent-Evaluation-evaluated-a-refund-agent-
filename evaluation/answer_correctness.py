# it checks "Does the final response match the expected output "

import sys 
from pathlib import Path
from uuid import uuid4

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)
#this metrix is to check "are we passing the correct arguments to our tools" 
from agent import agent
from dataset import dataset
from model import eval_model
from deepeval.metrics import GEval
from deepeval.integrations.langchain import CallbackHandler
from deepeval.test_case import ToolCall, LLMTestCase, SingleTurnParams
from deepeval import evaluate
from dotenv import load_dotenv

load_dotenv()
# here "evals_iterator" make the test async but we can make it sync by adding waits and check it one by one
# this callbackhandler will catch what the agent is saying and then it will run it on the metric which we decided on 
for golden in dataset.goldens:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config={"configurable": {"thread_id": str(uuid4())},
        "callbacks": [CallbackHandler()]}
    )

    actual_output = response["structured_response"].answer

    tools_called = []
    test_cases = []

    for message in response["messages"]:
        for tool_call in getattr(message, "tool_calls", []) or []:
            tools_called.append(
                ToolCall(name=tool_call["name"], input_parameters=tool_call["args"])
            )

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        expected_output=golden.expected_output
    )

    dataset.add_test_case(test_case)

metrics = [GEval(
    name= "Answer Correctness",
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],
    evaluation_steps= [
        "make sure that the actual output and the expected output have the same logical conclusion"
    ],
    threshold=0.8,
    model=eval_model,
    verbose_mode=True
)]

evaluate(test_cases=dataset.test_cases, metrics=metrics)