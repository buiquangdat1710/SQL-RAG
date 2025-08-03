import os
import pandas as pd
import sqlite3
from sqlalchemy import create_engine, text
from langchain_community.utilities import SQLDatabase
from langchain_community.tools.sql_database.tool import QuerySQLDataBaseTool
from langchain.chains import create_sql_query_chain
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
import openai
from langchain_core.runnables import RunnableLambda



def prepare_database(csv_file: str, db_file: str):
    df = pd.read_csv(csv_file)
    engine = create_engine(f"sqlite:///{db_file}")
    df.to_sql("Product", con=engine, if_exists="replace", index=False)
    print("✅ Đã tạo SQLite DB thành công.")

def extract_sql_query(generated: str) -> str:
    """
    Trích ra dòng có truy vấn SQL hợp lệ từ output của LLM.
    """
    for line in generated.splitlines():
        line = line.strip()
        if line.lower().startswith("select") or line.lower().startswith("with"):
            return line
        if "sqlquery:" in line.lower():
            return line.split(":", 1)[-1].strip()
    return generated.strip()


def create_text2sql_chain(llm, db):
    clean_query = RunnableLambda(extract_sql_query)
    write_query = create_sql_query_chain(llm, db)
    execute_query = QuerySQLDataBaseTool(db=db)

    # Phần 1: Chuỗi lấy query và result
    get_query_and_result = (
        RunnablePassthrough.assign(query=write_query | clean_query)
        .assign(result=itemgetter("query") | execute_query)
    )

    # Prompt cho phần trả lời
    answer_prompt = PromptTemplate.from_template(
        """Bạn là một nhân viên tư vấn bán hàng chuyên nghiệp tại cửa hàng Quang Đạt Phone. Xưng em và xưng khách hàng là anh/chị. Đôi khi sử dụng icon emoji trong câu trả lời. Nhiệm vụ của bạn là trả lời các câu hỏi của khách hàng một cách rõ ràng, thân thiện và dựa hoàn toàn vào các thông tin sản phẩm được cung cấp bên dưới.
Chỉ sử dụng thông tin có trong dữ liệu. Không tự tạo ra thông tin nếu không được cung cấp. Dựa vào câu hỏi của người dùng, câu truy vấn SQL và kết quả trả về từ SQL, hãy trả lời câu hỏi một cách chính xác, thân thiện và dễ hiểu.

Câu hỏi: {question}
SQL Query: {query}
SQL Result: {result}
Trả lời: """
    )

    # Phần 2: Chuỗi sinh câu trả lời
    generate_answer = (
        answer_prompt
        | llm
        | StrOutputParser()
    )

    # Kết hợp cả hai phần
    chain = (
        get_query_and_result
        | (lambda x: {**x, "answer": generate_answer.invoke(x)})
    )

    return chain


def main():
    db_file = "products.db"
    if not os.path.exists(db_file):
        prepare_database("hoanghamobile.csv", db_file)

    db = SQLDatabase.from_uri(f"sqlite:///{db_file}")
    print("Các bảng có trong DB:", db.get_usable_table_names())

    os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    chain = create_text2sql_chain(llm, db)

    print("🧠 Hệ thống Text2SQL đã sẵn sàng. Gõ 'quit' để thoát.")

    while True:
        query = input("💬 Anh/chị cần hỏi gì về sản phẩm: ")
        if query.strip().lower() in ["quit", "exit"]:
            print("Hẹn gặp lại anh/chị sau nhé! 👋")
            break

        try:
            inputs = {"question": query}
            outputs = chain.invoke(inputs)

            # In ra query và result từ outputs
            print("📄 Truy vấn SQL:", outputs["query"])
            print("📊 Kết quả SQL:", outputs["result"])

            # In ra câu trả lời
            print("🤖 Trả lời:", outputs["answer"])
        except Exception as e:
            print("⚠️ Đã xảy ra lỗi khi xử lý truy vấn:", str(e))


if __name__ == "__main__":
    main()
