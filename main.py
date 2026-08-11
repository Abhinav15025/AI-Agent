from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_agent
from tools import search_tool, wiki_tool, save_tool

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary:str
    sources: list[str]
    tools_used: list[str]

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0.7, max_output_tokens=1024)

'''response = llm.invoke("Write a short poem about the beauty of nature.")
print(response.content[0]['text'])'''

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

system_prompt = f"""
You are a research assistant that will help generate a research paper.
Answer the user query and use necessary tools.
Wrap the output in this format and provide no other text\n{parser.get_format_instructions()}
"""

tools = [search_tool, wiki_tool, save_tool]

agent_executor = create_agent(
    model = llm,
    system_prompt = system_prompt,
    tools = tools
)

query = input("What can I help you with?\n")
inputs = {"messages": [{"role": "user", "content": query}]}
raw_response = agent_executor.invoke(inputs)
#print(raw_response["messages"][0]["content"])
content_list = (raw_response["messages"][-1].content)
clean_text = content_list[0]['text']
print(clean_text)