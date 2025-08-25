import os
from agents import Agent,Runner,AsyncOpenAI,OpenAIChatCompletionsModel,function_tool
from agents.run import RunConfig
from dotenv import load_dotenv

load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
   raise ValueError("API_KEY Environment variable is not set.")

external_api_key = AsyncOpenAI(
   api_key=gemini_api_key,
   base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
   model="gemini-2.0-flash",
   openai_client=external_api_key
)


config = RunConfig(
   model=model,
   tracing_disabled=True,
)

@function_tool
def add(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b

def main():
   print("🧮 Wellcome to the MATH Tool Agent")


   agent = Agent(
      name="Math Tool Bot",
      instructions="A helpful Math Tool Agent.use the add tool to add two numbers.",
      model=model,
      tools=[add],
   )

   while True:
       user_question = input(" You :) =")
       if user_question.lower() in ["exit", "quit"]:
           print("Goodbye! 👋")
           break

   result = Runner.run_sync(agent, user_question, run_config=config)
   print("🤖 Bot :", result.final_output)

if __name__ == "__main__":
   main()
 
