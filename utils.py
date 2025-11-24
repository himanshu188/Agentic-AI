from IPython.display import display, HTML
import pandas as pd
import base64
import html
import os
from openai import OpenAI
import sqlite3
import random
from datetime import datetime, timedelta
from faker import Faker

def create_transactions_db(db_path='products.db', num_products=20, num_transactions=500):
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute('''
    CREATE TABLE transactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        product_id INTEGER,
        product_name TEXT,
        brand TEXT,
        category TEXT,
        color TEXT,
        action TEXT,
        qty_delta INTEGER,
        unit_price REAL,
        notes TEXT,
        ts DATETIME
    )
    ''')

    fake = Faker()
    products = []
    for _ in range(num_products):
        products.append({
            'product_id': fake.unique.random_number(digits=5),
            'product_name': fake.word().capitalize() + ' ' + fake.word(),
            'brand': fake.company(),
            'category': fake.word(),
            'color': fake.color_name(),
        })

    for _ in range(num_transactions):
        product = random.choice(products)
        action = random.choices(['insert', 'restock', 'sale', 'price_update'], weights=[5, 10, 80, 5], k=1)[0]
        
        if action == 'sale':
            qty_delta = -random.randint(1, 5)
            unit_price = round(random.uniform(10, 200), 2)
        elif action == 'restock':
            qty_delta = random.randint(5, 20)
            unit_price = None
        elif action == 'insert':
            qty_delta = random.randint(50, 100)
            unit_price = round(random.uniform(10, 200), 2)
        else: # price_update
            qty_delta = 0
            unit_price = round(random.uniform(10, 200), 2)

        ts = datetime.now() - timedelta(days=random.randint(0, 365))
        
        notes = fake.sentence()

        cursor.execute('''
        INSERT INTO transactions (product_id, product_name, brand, category, color, action, qty_delta, unit_price, notes, ts)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (product['product_id'], product['product_name'], product['brand'], product['category'], product['color'], action, qty_delta, unit_price, notes, ts.strftime('%Y-%m-%d %H:%M:%S')))

    conn.commit()
    conn.close()
    print(f"SQLite database '{db_path}' created with a single 'transactions' table (event-sourced).")


def get_schema(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    
    schema = ""
    for table_name in tables:
        table_name = table_name[0]
        schema += f"table name: {table_name}\n"
        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()
        for col in columns:
            schema += f"{col[1]} ({col[2]})\n"
    
    conn.close()
    return schema

def execute_sql(sql_query, db_path='products.db'):
    # Remove markdown backticks if present
    sql_query = sql_query.strip()[6:-3].strip()

    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(sql_query, conn)
        return df
    except Exception as e:
        return pd.DataFrame([{'error': str(e)}])
    finally:
        conn.close()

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

def pretty_print_chat_completion(response):
    """
    Pretty-print the steps and results of a chat completion with tool calls.
    Displays:
      - LLM tool call(s) (function name and arguments)
      - Tool response(s) (function name and return value)
      - Final assistant message
      - Tool sequence
    """
    from IPython.display import display, HTML
    import json
    html = ""
    # 1. Extract tool calls (if any)
    message = response.choices[0].message
    tool_calls = response.choices[0].intermediate_messages[0].tool_calls
    tool_sequence = []
    if tool_calls:
        for tool_call in tool_calls:
            func_name = tool_call.function.name
            args = tool_call.function.arguments
            tool_sequence.append(func_name)
            # Pretty print arguments
            try:
                args_str = json.dumps(json.loads(args), indent=2)
            except Exception:
                args_str = str(args)
            html += f"""
            <div style="border-left: 4px solid #444; margin: 10px 0; padding: 10px; background: #f0f0f0;">
                <strong style="color:#222;">🧠 LLM Action:</strong> <code>{func_name}</code>
                <pre style="color:#000; font-size:13px;">{args_str}</pre>
            </div>
            """
            # Tool response (if available)
            # (You may need to extract this from a follow-up message or from the response object)
            # For now, placeholder:
            tool_response = None  # <-- You would extract this from the response/messages
            if tool_response is not None:
                try:
                    tool_response_str = json.dumps(tool_response, indent=2)
                except Exception:
                    tool_response_str = str(tool_response)
                html += f"""
                <div style="border-left: 4px solid #007bff; margin: 10px 0; padding: 10px; background: #eef6ff;">
                    <strong style="color:#222;">🔧 Tool Response:</strong> <code>{func_name}</code>
                    <pre style="color:#000; font-size:13px;">{tool_response_str}</pre>
                </div>
                """
    # 2. Final assistant message
    if message.content:
        html += f"""
        <div style="border-left: 4px solid #28a745; margin: 20px 0; padding: 10px; background: #eafbe7;">
            <strong style="color:#222;">✅ Final Assistant Message:</strong>
            <p style="color:#000;">{message.content}</p>
        </div>
        """
    # 3. Tool sequence
    if tool_sequence:
        html += f"""
        <div style="border-left: 4px solid #666; margin: 20px 0; padding: 10px; background: #f8f9fa;">
            <strong style="color:#222;">🧭 Tool Sequence:</strong>
            <p style="color:#000;">{', '.join(tool_sequence)}</p>
        </div>
        """
    display(HTML(html))