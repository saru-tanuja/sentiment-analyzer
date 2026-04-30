import os
import json
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from flask import Flask, request, jsonify
from flask_cors import CORS
from pydantic import BaseModel, Field


load_dotenv()


class FinancialSentiment(BaseModel):
    sentiment: str = Field(description="The overall sentiment of the news. Must be 'bullish', 'bearish', or 'neutral'.")
    rationale: str = Field(description="A brief explanation for the sentiment based on the analyzed news articles.")


search_tool = TavilySearchResults(max_results=5)


llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-001", temperature=0)




sentiment_chain = (
    RunnablePassthrough.assign(
        context=lambda x: search_tool.invoke({"query": f"financial news for {x['company_name']}"})
    )
    | ChatPromptTemplate.from_messages(
        [
            ("system", "You are an expert financial news analyst. Your task is to analyze recent news and provide a sentiment and rationale."),
            ("user", "Analyze the financial sentiment for the company: {company_name}."),
            ("user", "Context from search results: {context}"),
            ("user", "Based on the context, strictly provide ONLY a JSON response in the format of a 'sentiment' key with value 'bullish', 'bearish', or 'neutral' and a 'rationale' key with a brief explanation. Do NOT include any other text or conversational elements.")
        ]
    )
    | llm.with_structured_output(FinancialSentiment)
)


app = Flask(__name__)
CORS(app)

@app.route('/analyze_sentiment', methods=['POST'])
def analyze_sentiment_api():
    """API endpoint to analyze financial sentiment based on user input."""
    data = request.json
    company_name = data.get("company_name")
    
    if not company_name:
        return jsonify({"error": "No company name provided"}), 400

    try:
       
        result = sentiment_chain.invoke({"company_name": company_name})
        
        
        sentiment = result.sentiment
        rationale = result.rationale
        
        return jsonify({"sentiment": sentiment, "rationale": rationale})
    except Exception as e:
        print(f"An error occurred: {e}")
        return jsonify({"error": "An internal server error occurred."}), 500

if __name__ == '__main__':
    app.run(debug=True)
    