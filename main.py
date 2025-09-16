import asyncio
from dotenv import load_dotenv

from livekit.agents import AgentSession, Agent, JobContext, WorkerOptions, cli, AutoSubscribe
from livekit.plugins import openai, silero, anthropic
from simple_tts import SimpleTTS

# Load environment variables if .env file exists
load_dotenv()

async def entrypoint(ctx: JobContext):
    # Connect to the room
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)  # if you want audio only
    print("Connected to LiveKit room")

    # Create the Agent (your voice assistant brain)
    assistant = Agent(
        instructions=(
            "You are a voice assistant. "
            "You are able to answer questions and help with tasks. "
            "Avoid usage of unpronounceable words."
        ),
    )

    print("Agent instance created")

    # Setup session that handles audio / speech pipeline
    # Using completely FREE solutions: Ollama for LLM, simple TTS
    ollama_llm = openai.LLM.with_ollama(model="llama3.2:1b")
    await ollama_llm.prewarm()
    
    session = AgentSession(
        vad=silero.VAD.load(),
        llm=ollama_llm,
        tts=SimpleTTS(),
        # optionally add turn detection or noise cancellation if desired
    )

    print("AgentSession created; starting session now")

    # Start session: this joins the room and gets media set up
    await session.start(agent=assistant, room=ctx.room)
    print("Session started, the agent should now appear & respond in the frontend")

    # If you want it to speak immediately:
    try:
        await session.generate_reply(instructions="Hello, I am a voice assistant. How can I help you today?")
        print("Greeting sent")
    except Exception as e:
        print(f"Failed to send greeting: {e}")
        print("Agent is running but LLM may not be responding properly")

    # Keep running
    await asyncio.Future()

if __name__ == "__main__":
    # Make sure to import AutoSubscribe properly
  

    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
