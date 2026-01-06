from src.core.context import Context
from src.models import ChatCompletionUserMessage, newChatCompletionUserMessage

def test_chat_completion_init():
    msg = ChatCompletionUserMessage(role="user", content="你好")
    assert msg.to_dict() == {
        "role": "user",
        "content": "你好",
    }, msg.to_dict()

def test_chat_completion_new():
    msg = newChatCompletionUserMessage("你好")
    assert msg.to_dict() == {
        "role": "user",
        "content": "你好",
    }, msg.to_dict()

def test_chat_completion_ctx():
    ctx = Context("系统提示词")
    ctx.append_user("你好")
    assert ctx.build() == [
        {
            "content": "系统提示词",
            "role": "system",
        },
        {
            "content": "你好",
            "role": "user",
        }
    ], ctx.build()

if __name__ == "__main__":
    test_chat_completion_init()
    test_chat_completion_new()
    test_chat_completion_ctx()
