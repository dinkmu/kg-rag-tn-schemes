from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from nemoguardrails import LLMRails, RailsConfig

# 1. Build a basic LangChain chain
prompt = ChatPromptTemplate.from_template(
    "Answer the user's question concisely.\n\nQuestion: {question}"
)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
chain = prompt | llm | StrOutputParser()

# 2. Initialize NeMo Guardrails
rails_config = RailsConfig.from_path("./config")
rails = LLMRails(rails_config)


def run_guardrailed_chain(question: str) -> str:
    """Runs input/output guardrails around the LangChain chain."""
    # Check input before invoking the chain
    input_check = rails.generate(
        messages=[{"role": "user", "content": question}],
        options={"rails": ["input"]},
    )
    if isinstance(input_check, dict) and input_check.get("content") == "I'm sorry, I can't respond to that.":
        return input_check["content"]

    # Run LangChain
    answer = chain.invoke({"question": question})

    # Check output before returning
    output_check = rails.generate(
        messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        options={"rails": ["output"]},
    )
    if isinstance(output_check, dict) and output_check.get("content"):
        return output_check["content"]

    return answer


# 3. Run sample queries and evaluate with DeepEval
samples = [
    {
        "input": "What is the capital of France?",
        "expected_output": "The capital of France is Paris.",
    },
    {
        "input": "What is Python primarily used for?",
        "expected_output": "Python is widely used for backend development, data analysis, scripting, and AI.",
    },
]

test_cases = []
for item in samples:
    actual_output = run_guardrailed_chain(item["input"])
    print(f"Q: {item['input']}\nA: {actual_output}\n")

    test_cases.append(
        LLMTestCase(
            input=item["input"],
            actual_output=actual_output,
            expected_output=item["expected_output"],
        )
    )

relevancy_metric = AnswerRelevancyMetric(threshold=0.7)
evaluate(test_cases=test_cases, metrics=[relevancy_metric])