from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerpApiGoogleSearchTool

# Load your secret keys from the .env file
load_dotenv()

# Give the magnifying glass (search tool) to the Researcher ONLY
search = SerpApiGoogleSearchTool()

# Agent 1: The Researcher (can search the web)
researcher = Agent(
    role="Tech News Researcher",
    goal="Find today's top 3 most important technology news stories.",
    backstory="You are a curious reporter who loves searching the web to find the latest tech updates.",
    tools=[search],
    verbose=True,
)

# Agent 2: The Writer (NO search tool—only writes from the Researcher's notes)
writer = Agent(
    role="Newsletter Writer",
    goal="Turn the Researcher's 3 tech stories into a short, clear 5-line newsletter.",
    backstory="You are a neat writer who turns messy research notes into fun, easy-to-read summaries.",
    verbose=True,
)

# Task 1: Find the top 3 tech news stories
find = Task(
    description="Search the web for today's top 3 tech news stories. For each story, give the title and a short 1-sentence summary.",
    expected_output="A clean numbered list of 3 current tech news stories with their title and a brief summary.",
    agent=researcher,
)

# Task 2: Turn Task 1's output into a 5-line newsletter
write = Task(
    description="Using ONLY the 3 stories from the Researcher, write a 5-line tech newsletter.",
    expected_output=(
        "Exactly 5 lines in this format:\n"
        "Tech in 5 lines\n"
        "1. <first story, one line>\n"
        "2. <second story, one line>\n"
        "3. <third story, one line>\n"
        "Why it matters: <one line>"
    ),
    agent=writer,
    context=[find],  # This hands the Researcher's notes to the Writer!
)

# Put the two agents together in a line (sequential order)
crew = Crew(
    agents=[researcher, writer],
    tasks=[find, write],
    process=Process.sequential,
    verbose=True,
)

# Start the teamwork!
print(crew.kickoff())