from IPython.display import display, HTML
import pandas as pd
import base64
import html
import os
from openai import OpenAI


def print_html(content, title=None, is_image=False):
    """
    A helper function to display content in a Jupyter Notebook with a title.
    Handles strings, pandas DataFrames, and images.

    Args:
        content (any): The content to display. Can be a string, DataFrame, or image path.
        title (str, optional): An optional title to display above the content. Defaults to None.
        is_image (bool, optional): Flag to indicate if the content is an image path. Defaults to False.
    """
    html_output = ""
    if title:
        html_output += f'<h3 style="font-family:-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Oxygen, Ubuntu, Cantarell, \'Open Sans\', \'Helvetica Neue\', sans-serif; color: #333;">{title}</h3>'

    # Handle image content
    if is_image or (isinstance(content, str) and content.lower().endswith(('.png', '.jpg', '.jpeg', '.gif'))):
        path = content
        try:
            with open(path, "rb") as f:
                img_data = base64.b64encode(f.read()).decode("utf-8")
            html_output += f'<div style="text-align: center;"><img src="data:image/png;base64,{img_data}" style="max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px; padding: 5px;"></div>'
        except FileNotFoundError:
            html_output += f'<p style="color: red;">Image not found at: {path}</p>'

    # Handle DataFrame content
    elif isinstance(content, pd.DataFrame):
        style = """
        <style>
            .custom-dataframe {
                border-collapse: collapse;
                width: auto;
                margin: 1em 0;
                font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Oxygen, Ubuntu, Cantarell, \'Open Sans\', \'Helvetica Neue\', sans-serif;
            }
            .custom-dataframe th, .custom-dataframe td {
                padding: 8px;
                border: 1px solid #ddd;
                text-align: left;
            }
            .custom-dataframe th {
                background-color: #f2f2f2;
            }
        </style>
        """
        html_output += style
        html_output += content.to_html(classes='custom-dataframe', border=0)

    # Handle string content
    elif isinstance(content, str):
        # Check if it looks like code
        if content.startswith("<execute_python>") or (
            '\n' in content and ('def ' in content or 'import ' in content or 'plt.' in content)
        ):
            escaped_content = html.escape(content)
            html_output += f'<div style="background-color: #f7f7f7; border: 1px solid #ddd; padding: 10px; border-radius: 4px; overflow-x: auto;"><pre><code>{escaped_content}</code></pre></div>'
        else:
            # Just a simple string
            html_output += f'<p style="font-family:-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Oxygen, Ubuntu, Cantarell, \'Open Sans\', \'Helvetica Neue\', sans-serif; font-size: 16px;">{content}</p>'

    # Fallback for other types
    else:
        escaped_content = html.escape(str(content))
        html_output += f'<pre>{escaped_content}</pre>'

    display(HTML(html_output))

def get_response(model: str, prompt: str) -> str:
    """
    Gets a response from an OpenAI model.

    Args:
        model (str): The name of the model to use.
        prompt (str): The prompt to send to the model.

    Returns:
        str: The model's response.
    """
    # It's good practice to use environment variables for API keys.
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set.")

    client = OpenAI(api_key=api_key)

    messages = [{"role": "user", "content": prompt}]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0, # for reproducibility
    )

    return response.choices[0].message.content

from anthropic import Anthropic

def image_openai_call(model_name, prompt, media_type, b64):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set.")

    client = OpenAI(api_key=api_key)

    data_url = f"data:{media_type};base64,{b64}"

    response = client.responses.create(
        model=model_name,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": data_url},
                ],
            }
        ],
        max_output_tokens=1024,
    )

    return response.output_text

def image_anthropic_call(model_name, prompt, media_type, b64):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set.")

    client = Anthropic(api_key=api_key)

    response = client.messages.create(
        model=model_name,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "input_image", "media_type": media_type, "data": b64},
                ],
            }
        ],
    )

    return response.content[0].text
