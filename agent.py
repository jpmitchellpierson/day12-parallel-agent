import os
import json
import asyncio
import time
from datetime import datetime
from anthropic import AsyncAnthropic
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

# AsyncAnthropic allows multiple API calls to run simultaneously
claude = AsyncAnthropic()
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

CURRENT_DATE = datetime.now().strftime("%B %d, %Y")


# --- SUBAGENT 1: Research Agent (now async) ---
async def research_agent(topic):
    print(f"  🔍 Research Agent started: {topic}")
    start = time.time()

    results = tavily.search(query=topic, max_results=5)
    content = ""
    for r in results["results"]:
        content += f"\n{r['title']}\n{r['content']}\n"

    response = await claude.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system="You are a research specialist. Summarize key findings concisely.",
        messages=[{
            "role": "user",
            "content": f"Summarize these search results about '{topic}':\n{content}"
        }]
    )

    elapsed = time.time() - start
    print(f"  ✅ Research Agent finished in {elapsed:.1f}s")
    return response.content[0].text


# --- SUBAGENT 2: Savings Finder Agent ---
async def savings_agent(category, location):
    print(f"  💰 Savings Agent started: {category} in {location}")
    start = time.time()

    query = f"best ways to save money on {category} in {location} 2026"
    results = tavily.search(query=query, max_results=5)
    content = ""
    for r in results["results"]:
        content += f"\n{r['title']}\n{r['content']}\n"

    response = await claude.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system="""You are a savings specialist. Extract specific, actionable savings 
opportunities. Focus on concrete dollar amounts and specific stores or apps.""",
        messages=[{
            "role": "user",
            "content": f"Find savings opportunities for {category} in {location}:\n{content}"
        }]
    )

    elapsed = time.time() - start
    print(f"  ✅ Savings Agent finished in {elapsed:.1f}s")
    return response.content[0].text


# --- SUBAGENT 3: Seasonal Advisor Agent ---
async def seasonal_agent(family_profile):
    print(f"  📅 Seasonal Agent started: for {CURRENT_DATE}")
    start = time.time()

    response = await claude.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system=f"""You are a seasonal savings advisor. Today is {CURRENT_DATE}.
Based on the current date and family profile, identify time-sensitive savings 
opportunities happening right now. Focus on upcoming holidays, seasonal sales, 
and time-sensitive deals.""",
        messages=[{
            "role": "user",
            "content": f"""Family Profile: {family_profile}

What time-sensitive savings opportunities should this family act on right now?"""
        }]
    )

    elapsed = time.time() - start
    print(f"  ✅ Seasonal Agent finished in {elapsed:.1f}s")
    return response.content[0].text


# --- SUBAGENT 4: Activities Agent ---
# NEW subagent — finds free/cheap kids activities
async def activities_agent(location, kids_ages):
    print(f"  🎨 Activities Agent started: {location}")
    start = time.time()

    query = f"free and cheap kids activities in {location} for ages {kids_ages}"
    results = tavily.search(query=query, max_results=5)
    content = ""
    for r in results["results"]:
        content += f"\n{r['title']}\n{r['content']}\n"

    response = await claude.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        system="""You are a family activities specialist. Find specific free or 
low-cost activities for kids. Include names of actual places, times, and costs.""",
        messages=[{
            "role": "user",
            "content": f"Find kids activities in {location} for ages {kids_ages}:\n{content}"
        }]
    )

    elapsed = time.time() - start
    print(f"  ✅ Activities Agent finished in {elapsed:.1f}s")
    return response.content[0].text


# --- SYNTHESIS AGENT ---
async def synthesis_agent(user_profile, research, savings, seasonal, activities):
    print(f"\n  📝 Synthesis Agent compiling briefing...")

    response = await claude.messages.create(
        model="claude-opus-4-7",
        max_tokens=2048,
        system=f"""You are a personal savings advisor compiling a weekly briefing.
Today is {CURRENT_DATE}.

Format as:

## This Week's Top Savings Opportunities

### Immediate Actions (Do This Week)
[2-3 most time-sensitive items]

### Grocery & Everyday Savings
[specific recommendations]

### Kids Activities (Free & Cheap)
[specific places and events]

### Seasonal Opportunities
[time-sensitive seasonal items]

## Estimated Monthly Savings Potential
[realistic estimate]""",
        messages=[{
            "role": "user",
            "content": f"""User Profile: {user_profile}

Research Findings:
{research}

Local Savings Opportunities:
{savings}

Seasonal Opportunities:
{seasonal}

Kids Activities:
{activities}

Compile these into a unified weekly savings briefing."""
        }]
    )

    return response.content[0].text


# --- THE PARALLEL ORCHESTRATOR ---
async def parallel_orchestrator(user_profile):
    print(f"\n🎯 Parallel Orchestrator starting")
    print(f"📅 Today's date: {CURRENT_DATE}")
    print("=" * 60)

    print("\n🚀 Launching all 4 subagents in parallel...\n")
    overall_start = time.time()

    # asyncio.gather runs all four agents SIMULTANEOUSLY
    # This is the key difference from yesterday — they don't wait for each other
    research, savings, seasonal, activities = await asyncio.gather(
        research_agent(f"money saving strategies families {user_profile['location']}"),
        savings_agent("groceries and household", user_profile["location"]),
        seasonal_agent(str(user_profile)),
        activities_agent(user_profile["location"], user_profile["kids_ages"])
    )

    parallel_time = time.time() - overall_start
    print(f"\n⚡ All 4 subagents completed in {parallel_time:.1f}s total")
    print(f"   (Sequential would have taken ~{parallel_time * 4:.1f}s)")

    # Synthesis still runs sequentially since it needs all prior outputs
    briefing = await synthesis_agent(
        str(user_profile), research, savings, seasonal, activities
    )

    total_time = time.time() - overall_start
    print(f"⏱️  Total time including synthesis: {total_time:.1f}s\n")

    return briefing


# --- INTERACTIVE SESSION ---
def run_parallel_orchestrator():
    print("\n🤖 Parallel Orchestrator Agent — Day 12")
    print("Multi-agent savings briefing with parallel execution\n")

    user_profile = {
        "name": "Justin",
        "location": "Durango, Colorado",
        "has_kids": True,
        "kids_ages": [8, 10],
        "monthly_savings_goal": 500
    }

    print(f"👤 User: {user_profile['name']} in {user_profile['location']}")
    print(f"👨‍👧‍👦 Family: 2 kids ages {user_profile['kids_ages']}")
    print(f"🎯 Monthly savings goal: ${user_profile['monthly_savings_goal']}\n")

    print("Press Enter to generate your briefing, or type 'quit' to exit.\n")

    while True:
        cmd = input("> ").strip()

        if cmd.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        # Run the async orchestrator
        briefing = asyncio.run(parallel_orchestrator(user_profile))

        print("\n📊 Your Savings Briefing:")
        print("=" * 60)
        print(briefing)
        print("\n")