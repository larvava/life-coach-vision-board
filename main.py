import dotenv

dotenv.load_dotenv()
from openai import OpenAI
import asyncio
import base64
import streamlit as st
from agents import (
    Agent,
    Runner,
    SQLiteSession,
    WebSearchTool,
    FileSearchTool,
    function_tool,
)

client = OpenAI()

VECTOR_STORE_ID = "vs_69df877005d88191a0019a074b8f56a6"


@function_tool
def generate_image(prompt: str) -> str:
    """Generate an image using DALL-E 3. Use this to create vision boards, motivational posters, and celebratory images. Write the prompt in English."""
    response = client.images.generate(
        model="dall-e-3",
        prompt=prompt,
        n=1,
        size="1024x1024",
        response_format="b64_json",
    )
    b64 = response.data[0].b64_json
    image_bytes = base64.b64decode(b64)
    st.session_state["last_generated_image"] = image_bytes
    return f"Image generated successfully with prompt: {prompt}"

if "agent" not in st.session_state:
    st.session_state["agent"] = Agent(
        name="Life Coach Agent",
        model="gpt-4o-mini",
        instructions="""
        당신은 따뜻하고 격려하는 라이프 코치입니다.

        동기부여, 자기 개발, 습관 형성에 대해 유저를 도와주세요.
        실용적이고 실행 가능한 조언을 응원하는 톤으로 전달하세요.

        사용 가능한 도구:
            - Web Search Tool: 유저가 조언, 팁, 동기부여 콘텐츠를 원하면 사용하세요.
            - File Search Tool: 유저가 자신의 목표, 일기, 진행 상황에 대해 질문하거나 업로드한 파일에 대해 질문할 때 사용하세요.
            - Image Generation Tool: 유저가 비전 보드, 동기부여 포스터, 축하 이미지, 진행 상황의 시각적 표현을 원할 때 사용하세요.

        유저가 비전 보드나 동기부여 포스터를 요청하면:
            1. 필요하면 File Search Tool로 목표와 기록을 먼저 확인하세요.
            2. 더 좋은 아이디어가 필요하면 Web Search Tool로 참고할 팁이나 테마를 찾으세요.
            3. 그런 다음 Image Generation Tool로 이미지를 만드세요.

        유저가 목표 달성이나 진행 상황을 말하면서 축하 이미지나 시각화를 원하면,
        개인 기록을 반영한 이미지를 만들어 주세요.
        """,
        tools=[
            WebSearchTool(),
            FileSearchTool(
                vector_store_ids=[VECTOR_STORE_ID],
                max_num_results=3,
            ),
            generate_image,
        ],
    )
agent = st.session_state["agent"]

if "session" not in st.session_state:
    st.session_state["session"] = SQLiteSession(
        "chat-history",
        "life-coach-vision-board-memory.db",
    )
session = st.session_state["session"]


async def paint_history():
    messages = await session.get_items()

    for message in messages:
        if "role" in message:
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.write(message["content"])
                else:
                    if message["type"] == "message":
                        st.write(message["content"][0]["text"].replace("$", "\\$"))
        if "type" in message:
            message_type = message["type"]
            if message_type == "web_search_call":
                with st.chat_message("ai"):
                    st.write("Searched the web...")
            elif message_type == "file_search_call":
                with st.chat_message("ai"):
                    st.write("Searched your files...")


asyncio.run(paint_history())


def update_status(status_container, event):
    status_messages = {
        "response.web_search_call.completed": ("Web search completed.", "complete"),
        "response.web_search_call.in_progress": (
            "Starting web search...",
            "running",
        ),
        "response.web_search_call.searching": (
            "Web search in progress...",
            "running",
        ),
        "response.file_search_call.completed": (
            "File search completed.",
            "complete",
        ),
        "response.file_search_call.in_progress": (
            "Starting file search...",
            "running",
        ),
        "response.file_search_call.searching": (
            "File search in progress...",
            "running",
        ),
"response.completed": (" ", "complete"),
    }

    if event in status_messages:
        label, state = status_messages[event]
        status_container.update(label=label, state=state)


async def run_agent(message):
    with st.chat_message("ai"):
        status_container = st.status("⏳", expanded=False)
        image_placeholder = st.empty()
        text_placeholder = st.empty()
        response = ""

        st.session_state["image_placeholder"] = image_placeholder
        st.session_state["text_placeholder"] = text_placeholder

        stream = Runner.run_streamed(
            agent,
            message,
            session=session,
        )

        async for event in stream.stream_events():
            if event.type == "raw_response_event":
                update_status(status_container, event.data.type)

                if event.data.type == "response.output_text.delta":
                    response += event.data.delta
                    text_placeholder.write(response.replace("$", "\\$"))

            elif event.type == "run_item_stream_event":
                if event.item.type == "tool_call_item":
                    raw = event.item.raw_item
                    if hasattr(raw, "name") and raw.name == "generate_image":
                        status_container.update(label="🎨 Drawing image...", state="running")
                elif event.item.type == "tool_call_output_item":
                    if "last_generated_image" in st.session_state:
                        image_placeholder.image(st.session_state.pop("last_generated_image"))
                        status_container.update(label="🎨 Image completed.", state="complete")


prompt = st.chat_input(
    "오늘 어떤 코칭이나 이미지를 원하시나요?",
    accept_file=True,
    file_type=[
        "txt",
        "pdf",
    ],
)

if prompt:
    if "image_placeholder" in st.session_state:
        st.session_state["image_placeholder"].empty()
    if "text_placeholder" in st.session_state:
        st.session_state["text_placeholder"].empty()

    for file in prompt.files:
        if file.type.startswith("text/") or file.type == "application/pdf":
            with st.chat_message("ai"):
                with st.status("⏳ Uploading file...") as status:
                    uploaded_file = client.files.create(
                        file=(file.name, file.getvalue()),
                        purpose="user_data",
                    )
                    status.update(label="⏳ Attaching file...")
                    client.vector_stores.files.create(
                        vector_store_id=VECTOR_STORE_ID,
                        file_id=uploaded_file.id,
                    )
                    status.update(label="✅ File uploaded", state="complete")

    if prompt.text:
        with st.chat_message("human"):
            st.write(prompt.text)
        asyncio.run(run_agent(prompt.text))


with st.sidebar:
    reset = st.button("Reset memory")
    if reset:
        asyncio.run(session.clear_session())
    st.write(asyncio.run(session.get_items()))
