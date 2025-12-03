"""Unified LangChain module for review analysis, sentiment, and RAG Q&A"""

import os
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


# LLM with retry
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv('GOOGLE_API_KEY'),
    temperature=0.7
).with_retry(stop_after_attempt=3, wait_exponential_jitter=True)


class ReviewAnalyzer:
    """Unified analyzer for sentiment, insights, and Q&A"""
    
    def __init__(self):
        self.vectorstore = None
        self.retriever = None
        print("ReviewAnalyzer initialized")
    
    def analyze_sentiment(self, df):
        """Batch sentiment analysis using LLM"""
        text_reviews = df[df['has_text']]['caption'].tolist()
        if not text_reviews:
            df['sentiment'] = 'NEUTRAL'
            df['sentiment_score'] = 0.0
            return df
        
        # Batch prompt for efficiency
        prompt = PromptTemplate.from_template(
            """Classify each review as POSITIVE or NEGATIVE. Return JSON array only.
Reviews:
{reviews}

Return format: [{{"sentiment": "POSITIVE", "score": 0.95}}, ...]"""
        )
        
        chain = prompt | llm | StrOutputParser()
        
        # Process in batches of 50
        all_sentiments = []
        for i in range(0, len(text_reviews), 50):
            batch = text_reviews[i:i+50]
            reviews_text = "\n".join([f"{j+1}. {r[:200]}" for j, r in enumerate(batch)])
            
            try:
                result = chain.invoke({"reviews": reviews_text})
                # Parse JSON from response
                json_str = result.strip()
                if "```" in json_str:
                    json_str = json_str.split("```")[1].replace("json", "").strip()
                sentiments = json.loads(json_str)
                all_sentiments.extend(sentiments)
            except Exception as e:
                print(f"Sentiment batch error: {e}, using fallback")
                all_sentiments.extend([{"sentiment": "NEUTRAL", "score": 0.5}] * len(batch))
        
        # Map sentiments back to dataframe
        df['sentiment'] = 'NEUTRAL'
        df['sentiment_score'] = 0.0
        
        for idx, (df_idx, _) in enumerate(df[df['has_text']].iterrows()):
            if idx < len(all_sentiments):
                df.loc[df_idx, 'sentiment'] = all_sentiments[idx].get('sentiment', 'NEUTRAL')
                df.loc[df_idx, 'sentiment_score'] = all_sentiments[idx].get('score', 0.5)
        
        counts = df[df['has_text']]['sentiment'].value_counts()
        print(f"Sentiment: Positive={counts.get('POSITIVE', 0)} Negative={counts.get('NEGATIVE', 0)}")
        return df
    
    def build_rag(self, df):
        """Build RAG vector store from reviews"""
        texts = df[df['has_text']]['caption'].tolist()
        embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
        self.vectorstore = Chroma.from_texts(texts, embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 15})
        print(f"RAG built with {len(texts)} reviews")
        return {"count": len(texts)}
    
    def generate_insights(self, df):
        """Generate AI insights from reviews"""
        text_reviews = df[df['has_text']]
        sentiment_counts = text_reviews['sentiment'].value_counts().to_dict()
        
        stats = {
            'avg_rating': df['rating'].mean(),
            'total': len(df),
            'with_text': len(text_reviews),
            'positive': sentiment_counts.get('POSITIVE', 0),
            'neutral': sentiment_counts.get('NEUTRAL', 0),
            'negative': sentiment_counts.get('NEGATIVE', 0)
        }
    
        reviews_text = "\n".join([
            f"{row['rating']}★ [{row['sentiment']}]: {row['caption'][:300]}"
            for _, row in text_reviews.head(15).iterrows()
        ])
        
        prompt = PromptTemplate.from_template(
            """Analyze these reviews briefly:

Data: {total} reviews ({with_text} with text) | Avg: {avg_rating:.1f}/5 
Sentiment: {positive} Positive, {neutral} Neutral, {negative} Negative

Sample reviews:
{reviews}

Provide ONLY:
1. Top positive highlights - 1-2 lines max
2. Top negative pain points - 1-2 lines max  
3. Customer tips - 1-2 lines max

Keep it crisp and professional. No markdown headers."""
        )
        
        chain = prompt | llm | StrOutputParser()
        
        print("Generating insights...")
        analysis = chain.invoke({**stats, "reviews": reviews_text})
        return {**stats, 'analysis': analysis}
    
    def ask_question(self, question, df):
        """Answer question using RAG"""
        if self.retriever:
            # RAG-enhanced answer
            docs = self.retriever.invoke(question)
            context = "\n".join([d.page_content for d in docs])
            
            prompt = PromptTemplate.from_template(
                """Based on these reviews, answer the question concisely.

Reviews:
{context}

Question: {question}
Answer:"""
            )
            chain = prompt | llm | StrOutputParser()
            return chain.invoke({"context": context, "question": question})
        
        # Fallback without RAG
        text_reviews = df[df['has_text']]
        reviews_text = "\n".join([
            f"{row['rating']}⭐: {row['caption'][:300]}" 
            for _, row in text_reviews.head(15).iterrows()
        ])
        
        prompt = PromptTemplate.from_template(
            """You are analyzing restaurant reviews.
Total: {total} | Average: {avg_rating:.1f}/5

Reviews:
{reviews}

Question: {question}
Answer:"""
        )
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({
            "total": len(df),
            "avg_rating": df['rating'].mean(),
            "reviews": reviews_text,
            "question": question
        })
