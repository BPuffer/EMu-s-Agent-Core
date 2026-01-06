import sys
from pydantic_typeddict_converting import convert_message_to_assistant_param
from openai.types.chat import ChatCompletionMessage
from openai.types.chat.function_call import FunctionCall

# 创建一个简单的测试用例
def test_convert_message_to_assistant_param():
    """测试将ChatCompletionMessage转换为ChatCompletionAssistantMessageParam的函数"""
    # 创建一个测试消息
    message = ChatCompletionMessage(
        content="Hello, this is a test message.",
        role="assistant"
    )
    
    # 添加function_call（可选）
    try:
        message.function_call = FunctionCall(
            name="test_function",
            arguments="{\"param\": \"value\"}"
        )
    except AttributeError:
        # 如果无法直接设置属性，使用另一种方式
        pass
    
    # 执行转换
    try:
        result = convert_message_to_assistant_param(message)
        print("转换成功!")
        print(f"转换结果: {result}")
        
        # 验证转换结果
        assert result['role'] == 'assistant'
        assert result['content'] == message.content
        
        print("测试通过!")
        return True
    except Exception as e:
        print(f"转换失败: {e}")
        return False

if __name__ == "__main__":
    success = test_convert_message_to_assistant_param()
    sys.exit(0 if success else 1)