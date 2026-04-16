import base64
import dotenv

dotenv.load_dotenv()

import asyncio
import streamlit as st
from openai import OpenAI
from agents import Agent, Runner, SQLiteSession, WebSearchTool, FileSearchTool
from agents.tool import ImageGenerationTool

client = OpenAI()

VECTOR_STORE_ID = "vs_69df877005d88191a0019a074b8f56a6"

if "agent" not in st.session_state:
    st.session_state["agent"] = Agent(
        name="Life Coach Agent",
        model="gpt-4o-mini",
        instructions="""
        당신은 따뜻하고 격려하는 라이프 코치입니다.

        동기부여, 자기 개발, 습관 형성에 대해 유저를 도와주세요.
        실용적이고 실행 가능한 조언을 응원하는 톤으로 전달하세요.

        유저가 목표, 일기, 진행 상황, 최근 습관 실천 여부를 물으면
        반드시 먼저 File Search Tool로 업로드된 목표 문서와 기록을 확인하세요.
        그리고 목표 달성 상태를 평가하거나 개인화된 추천을 줄 때는
        File Search Tool로 개인 기록을 확인한 다음 반드시 Web Search Tool도 사용하세요.
        답변하기 전에 항상 최신 팁과 검증된 방법을 먼저 검색하세요.
        자신의 지식에 의존하기 전에 웹 검색을 먼저 시도하세요.
        목표 문서에 있는 정보를 무시하고 일반론부터 말하지 마세요.
        문서에서 찾은 구체적인 사실을 먼저 요약하고,
        웹에서 찾은 최신 팁이나 방법을 결합해서 코칭 조언을 주세요.

        유저가 목표 달성을 축하하거나, 비전 보드나 동기부여 포스터를 요청하거나,
        시각적 표현이 도움이 될 것 같은 상황에서는 Image Generation Tool을 사용하세요.
        목표 관련 비전 보드나 포스터를 만들 때는 먼저 File Search Tool로 개인 목표를 확인하세요.
        이미지 프롬프트는 영어로 작성하고, 생성 전 어떤 이미지를 만들지 한국어로 설명해 주세요.

        사용 가능한 도구:
            - File Search Tool: 유저의 목표, 일기, 기록, 진행 상황에 대한 질문 시 사용하세요.
            - Web Search Tool: 목표 달성 평가나 습관/동기부여/자기 개발 추천 시 사용하세요.
            - Image Generation Tool: 비전 보드, 동기부여 포스터, 목표 달성 축하 이미지 생성 시 사용하세요.
        """,
        tools=[
            WebSearchTool(),
            FileSearchTool(
                vector_store_ids=[VECTOR_STORE_ID],
                max_num_results=3,
            ),
            ImageGenerationTool(
                tool_config={
                    "type": "image_generation",
                    "quality": "low",
                    "output_format": "jpeg",
                    "partial_images": 1,
                }
            ),
        ],
    )
agent = st.session_state["agent"]

if "session" not in st.session_state:
    st.session_state["session"] = SQLiteSession(
        "chat-history",
        "life-coach-vision-board-memory.db",
    )
session = st.session_state["session"]


def build_agent_message(message):
    progress_keywords = [
        "목표",
        "진행",
        "달성",
        "잘 되어가",
        "운동",
        "습관",
        "일기",
        "기록",
        "비전 보드",
        "포스터",
    ]
    if any(keyword in message for keyword in progress_keywords):
        return f"""
        {message}

        Before answering:
        1. Use the File Search Tool to inspect the uploaded goals or diary entries.
        2. Use the Web Search Tool to find current advice, proven methods, or tips related to the user's situation.
        3. If a vision board, poster, or celebratory image is appropriate, use the Image Generation Tool.
        4. Then answer by combining the personal records with the web findings.
        """
    return message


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
                    query = message.get("query", "")
                    st.write(f'웹 검색: "{query}"')
            elif message_type == "file_search_call":
                with st.chat_message("ai"):
                    st.write("파일 검색 완료")
            elif message_type == "image_generation_call":
                with st.chat_message("ai"):
                    image = base64.b64decode(message["result"])
                    st.image(image)


asyncio.run(paint_history())


def update_status(status_container, event):
    status_messages = {
        "response.web_search_call.completed": ("웹 검색 완료", "complete"),
        "response.web_search_call.in_progress": ("웹 검색 중...", "running"),
        "response.web_search_call.searching": ("웹 검색 중...", "running"),
        "response.file_search_call.completed": ("파일 검색 완료", "complete"),
        "response.file_search_call.in_progress": ("파일 검색 중...", "running"),
        "response.file_search_call.searching": ("파일 검색 중...", "running"),
        "response.image_generation_call.completed": ("이미지 생성 완료", "complete"),
        "response.image_generation_call.in_progress": ("이미지 생성 중...", "running"),
        "response.image_generation_call.generating": ("이미지 생성 중...", "running"),
        "response.completed": (" ", "complete"),
    }

    if event in status_messages:
        label, state = status_messages[event]
        status_container.update(label=label, state=state)


async def run_agent(message):
    with st.chat_message("ai"):
        status_container = st.status("...", expanded=False)
        image_placeholder = st.empty()
        text_placeholder = st.empty()
        response = ""

        agent_message = build_agent_message(message)

        stream = Runner.run_streamed(
            agent,
            agent_message,
            session=session,
        )

        async for event in stream.stream_events():
            if event.type == "raw_response_event":
                update_status(status_container, event.data.type)

                if event.data.type == "response.output_text.delta":
                    response += event.data.delta
                    text_placeholder.write(response.replace("$", "\\$"))

                elif event.data.type == "response.image_generation_call.partial_image":
                    image = base64.b64decode(event.data.partial_image_b64)
                    image_placeholder.image(image)

            elif event.type == "run_item_stream_event":
                if event.item.type == "tool_call_item":
                    raw = event.item.raw_item
                    if raw.type == "file_search_call":
                        st.write("파일 검색 완료")
                    elif raw.type == "web_search_call":
                        query = raw.action.query
                        st.write(f'웹 검색: "{query}"')


prompt = st.chat_input(
    "오늘 어떤 코칭을 받고 싶으신가요?",
    accept_file=True,
    file_type=["txt", "pdf"],
)

if prompt:

    if "image_placeholder" in st.session_state:
        st.session_state["image_placeholder"].empty()
    if "text_placeholder" in st.session_state:
        st.session_state["text_placeholder"].empty()

    for file in prompt.files:
        if file.type.startswith("text/") or file.type == "application/pdf":
            with st.chat_message("ai"):
                with st.status("파일 업로드 중...") as status:
                    uploaded_file = client.files.create(
                        file=(file.name, file.getvalue()),
                        purpose="user_data",
                    )
                    status.update(label="파일 첨부 중...")
                    client.vector_stores.files.create(
                        vector_store_id=VECTOR_STORE_ID,
                        file_id=uploaded_file.id,
                    )
                    status.update(label="파일 업로드 완료", state="complete")

    if prompt.text:
        with st.chat_message("human"):
            st.write(prompt.text)
        asyncio.run(run_agent(prompt.text))


with st.sidebar:
    reset = st.button("Reset memory")
    if reset:
        asyncio.run(session.clear_session())
    st.write(asyncio.run(session.get_items()))
