from typing import Union

Prompt = Union[str, "Context"]

def dict_to_equal_comma_string(dictionary):
    result = []
    for key, value in dictionary.items():
        result.append(f"{key}={value}")
    return ', '.join(result)
