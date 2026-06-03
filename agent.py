from agno.agent import Agent, RunResponse
from agno.models.deepseek import DeepSeek
from dotenv import load_dotenv
from agno.playground import Playground, serve_playground_app
from agno.storage.agent.sqlite import SqliteAgentStorage
import os

load_dotenv()  # Load environment variables from the .env file

# Now you can access the variables
api_key = os.getenv('DEEPSEEK_API_KEY')

agent_storage: str = "tmp/agents.db"

agent = Agent(model=DeepSeek(id='deepseek-chat', api_key=api_key), markdown=True)

# Print the response in the terminal
# agent.print_response("what is a good place to eat in singapore?")

app = Playground(agents=[agent]).get_app()

if __name__ == "__main__":
    serve_playground_app("playground:app", reload=True)