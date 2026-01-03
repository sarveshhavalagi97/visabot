import os
import uuid
import json
from dotenv import load_dotenv
from pymongo import MongoClient
from typing import TypedDict, Annotated, List, Dict, Any
import operator

# LangChain & LangGraph Imports
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain_community.llms import HuggingFacePipeline

# --- 1. INITIAL SETUP ---
load_dotenv()

# Connect to MongoDB
client = MongoClient(os.getenv("MONGO_URI"))
db = client['visa_database']

# Initialize Gemini LLM
# llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
# llm = ChatOllama(model="llama3:8b-instruct", temperature=0)

# REPLACE your current DialoGPT initialization with this:
print("Loading DialoGPT-large model (this may take 2-5 minutes)...")
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-large")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-large")

# Add padding token if missing
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=500,           # ✅ FIX: Use max_new_tokens instead of max_length
    temperature=0,
    do_sample=False,
    pad_token_id=tokenizer.eos_token_id,
    repetition_penalty=1.1,       # ✅ Reduce repetition
    truncation=True,              # ✅ Allow truncation of long inputs
)

llm = HuggingFacePipeline(pipeline=pipe)
print("DialoGPT-large model loaded successfully!")


# --- 2. DATABASE SCHEMA CONTEXT ---
DATABASE_SCHEMA = """
# MongoDB Collections Schema

## 1. Country Collection
- _id: ObjectId
- IsoCode2: string (2-letter country code, e.g., "IN", "AL")
- IsoCode3: string (3-letter country code)
- Contents.en-US.Name: string (official country name)
- CurrencyCode: string
- Status: string

## 2. CountryAgeRules Collection
- _id: ObjectId
- IsoCode2: string (references Country.IsoCode2)
- Adult: {Start: number (months), End: number (months)}
- Child: {Start: number, End: number}
- Infant: {Start: number, End: number}
- Status: string

## 3. CountryDocument Collection
- _id: ObjectId
- IsoCode2: string (references Country.IsoCode2)
- Documents: array of {
    Code: string (e.g., "PASSPORT", "PHOTO", "NAT_ID")
    Contents.en-US.Name: string
    Contents.en-US.Description: string
    IsMandatory: boolean
    Status: string
  }

## 4. VisaSKU Collection
- _id: ObjectId
- IsoCode2: string (references Country.IsoCode2)
- PurposeCode: string (e.g., "TOURS", "BUSNS", "STUDT", "WORKS")
- ValidityCodes: {
    EntryType: string (e.g., "SINGL", "DBLNT", "MULTI")
    Validity: string (e.g., "VV30D", "VV90D", "VV365D")
    StayDuration: string (e.g., "ST14D", "ST30D", "ST90D")
    VisaMode: string (e.g., "EVIS", "STKR", "VOA")
    StayWindow: string (e.g., "WIN30", "WIN90")
    Processing: string (e.g., "STAND", "EXPRS", "SUPRX")
  }
- Status: string

## 5. SkuPricing Collection
- _id: ObjectId
- SkuId: ObjectId (references VisaSKU._id)
- VendorCosts: array of {
    Code: string
    IsPrimary: boolean
    TotalCost: Decimal128
    CurrencyCode: string
    TaxableAmount: Decimal128
    TaxAmount: Decimal128
  }

## 6. VisaMode Collection
- _id: ObjectId
- Code: string (e.g., "EVIS", "STKR", "VOA", "ETA")
- Contents.en-US.Name: string
- Contents.en-US.Description: string
- Steps: array of {Order, Title, Description}
"""

# --- 3. TEXT-TO-MQL CONVERSION FUNCTION ---
def text_to_mql(user_query: str, conversation_history: str = "") -> Dict[str, Any]:
    """
    Converts natural language query to MongoDB aggregation pipeline using AI.
    Returns a structured query plan with collection, pipeline, and interpretation.
    """
    
    TEXT_TO_MQL_PROMPT = """You are an expert MongoDB query generator specializing in visa and travel document databases.

<< DATABASE SCHEMA >>
{schema}

<< CODE MAPPINGS >>
**Country Codes:**
- Use IsoCode2 for queries (2-letter codes like "IN", "US", "AL")

**Purpose Codes:**
- TOURS: Tourist/Tourism
- BUSNS: Business
- STUDT: Student/Study
- WORKS: Work/Employment

**Entry Types:**
- SINGL: Single Entry
- DBLNT: Double Entry
- MULTI: Multi Entry

**Visa Modes:**
- EVIS: eVisa (electronic visa)
- STKR: Sticker Visa
- VOA: Visa on Arrival
- ETA: Electronic Travel Authorization

**Processing Types:**
- STAND: Standard Processing
- EXPRS: Express Processing
- SUPRX: Super Express Processing

**Stay Duration:**
- ST14D: 14 Days
- ST30D: 30 Days
- ST90D: 90 Days

**Validity:**
- VV30D: 30 Days Validity
- VV90D: 90 Days Validity
- VV365D: 365 Days (1 Year) Validity

**Stay Window:**
- WIN30: 30 Days Window
- WIN90: 90 Days Window
- WIN06: 6 Months Window

<< CONVERSATION HISTORY >>
{history}

<< USER QUERY >>
{query}

<< TASK >>
Analyze the user's query and generate a MongoDB query plan. Your response MUST be a valid JSON object with this exact structure:

{{
  "query_type": "one of: age_rules, documents, visa_options, visa_costs, visa_mode_info, country_lookup",
  "target_country": "ISO code or country name mentioned",
  "filters": {{
    "purpose": "if applicable (TOURS/BUSNS/STUDT/WORKS)",
    "visa_mode": "if applicable (EVIS/STKR/VOA/ETA)",
    "entry_type": "if applicable (SINGL/DBLNT/MULTI)",
    "processing": "if applicable (STAND/EXPRS/SUPRX)"
  }},
  "collection": "primary collection to query",
  "pipeline": [
    {{"$match": {{"field": "value"}}}},
    {{"$lookup": {{"from": "collection", "localField": "field", "foreignField": "field", "as": "alias"}}}},
    {{"$project": {{"field": 1}}}}
  ],
  "explanation": "brief explanation of what this query does"
}}

**IMPORTANT RULES:**
1. ALWAYS include a valid MongoDB aggregation pipeline
2.  **CRITICAL FOR COUNTRY LOOKUPS:** To find a country, you MUST search in BOTH the official name and its acronyms. The query must check if the user's input matches EITHER "Contents.en-US.Name" OR an element in the "Contents.en-US.Acronyms" array.
3.  **Use the `$or` operator for this check.** Both conditions inside the `$or` must use a case-insensitive `$regex` match. This is the most robust method.
4.  **CRITICAL FOR COST QUERIES:** After joining with SkuPricing, you MUST unwind the "VendorCosts" array and then add a `$match` stage to filter for documents where "IsPrimary" is true. This is essential.
5. Use proper field paths (e.g., "Contents.en-US.Name" not "Name")
6. Filter by Status: "ACTIVE" where applicable
7. Return ONLY valid JSON, no markdown, no explanations outside the JSON

**EXAMPLES:**

Query: "What documents do I need for India?"
{{
  "query_type": "documents",
  "target_country": "India",
  "filters": {{}},
  "collection": "Country",
  "pipeline": [
    {{"$match": {{
      "$or": [
        {{"Contents.en-US.Name": {{"$regex": "India", "$options": "i"}}}},
        {{"Contents.en-US.Acronyms": {{"$regex": "India", "$options": "i"}}}}
      ]
    }}}},
    {{"$lookup": {{"from": "CountryDocument", "localField": "IsoCode2", "foreignField": "IsoCode2", "as": "docs"}}}},
    {{"$unwind": "$docs"}},
    {{"$project": {{"Documents": "$docs.Documents", "CountryName": "$Contents.en-US.Name"}}}}
  ],
  "explanation": "Finds a country matching 'India' in its name OR acronyms, then joins with CountryDocument."
}}

Query: "Show me tourist visa costs for usa"
{{
  "query_type": "visa_costs",
  "target_country": "usa",
  "filters": {{"purpose": "TOURS"}},
  "collection": "Country",
  "pipeline": [
    {{"$match": {{
      "$or": [
        {{"Contents.en-US.Name": {{"$regex": "usa", "$options": "i"}}}},
        {{"Contents.en-US.Acronyms": {{"$regex": "usa", "$options": "i"}}}}
      ]
    }}}},
    {{"$lookup": {{"from": "VisaSKU", "localField": "IsoCode2", "foreignField": "IsoCode2", "as": "sku_info"}}}},
    {{"$unwind": "$sku_info"}},
    {{"$match": {{"sku_info.PurposeCode": "TOURS", "sku_info.Status": "ACTIVE"}}}},
    {{"$lookup": {{"from": "SkuPricing", "localField": "sku_info._id", "foreignField": "SkuId", "as": "pricing"}}}},
    {{"$unwind": "$pricing"}},
    {{"$unwind": "$pricing.VendorCosts"}},
    {{"$match": {{"pricing.VendorCosts.IsPrimary": true}}}},
    {{"$project": {{
      "_id": 0,
      "CountryName": "$Contents.en-US.Name",
      "PurposeCode": "$sku_info.PurposeCode",
      "ValidityCodes": "$sku_info.ValidityCodes",
      "PrimaryVendorCost": "$pricing.VendorCosts"
    }}}}
  ],
  "explanation": "Finds a country, joins with VisaSKU for active tourist visas, joins with SkuPricing, and then filters to select only the primary vendor's cost details."
}}

Now generate the query plan for the user's query:
"""

    prompt = PromptTemplate(
        template=TEXT_TO_MQL_PROMPT,
        input_variables=["schema", "query"]  # ✅ REMOVED 'history' from input_variables
    )
    
    # Create chain
    chain = prompt | llm
    
    try:
        response = chain.invoke({
            "schema": DATABASE_SCHEMA,
            "history": conversation_history,  # ✅ NOW passing history
            "query": user_query
        })
        
        # Handle both string and response object
        if hasattr(response, 'content'):
            content = response.content.strip()
        else:
            content = str(response).strip()
        
        print(f"Raw response: {content}")
        
        # Clean JSON extraction
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]
        
        content = content.strip()
        
        # Find JSON object
        if not content.startswith("{"):
            start_idx = content.find("{")
            end_idx = content.rfind("}") + 1
            if start_idx != -1 and end_idx != 0:
                content = content[start_idx:end_idx]
        
        query_plan = json.loads(content)
        return query_plan
        
    except json.JSONDecodeError as e:
        print(f"JSON Parse Error: {e}")
        print(f"Raw response: {content}")
        return {"error": "Failed to parse query plan"}
    except Exception as e:
        print(f"Error in text_to_mql: {e}")
        return {"error": str(e)}



# --- 4. EXECUTE MQL QUERY ---
def execute_mql_query(query_plan: Dict[str, Any]) -> Dict[str, Any]:
    """
    Executes the MongoDB query generated by the AI and returns results.
    """
    if "error" in query_plan:
        return query_plan
    
    try:
        collection_name = query_plan.get("collection") # identify which collection to query
        pipeline = query_plan.get("pipeline", []) # pipeline is created by above text_to_mql function
        
        print(f"\n--- Executing Query on {collection_name} ---")
        print(f"Pipeline: {json.dumps(pipeline, indent=2)}")
        
        collection = db[collection_name]
        results = list(collection.aggregate(pipeline)) # Run it on MongoDB
        
        print(f"Results count: {len(results)}")
        
        return {
            "query_type": query_plan.get("query_type"),
            "target_country": query_plan.get("target_country"),
            "filters": query_plan.get("filters", {}),
            "results": results,
            "explanation": query_plan.get("explanation")
        }
        
    except Exception as e:
        print(f"Error executing MQL: {e}")
        import traceback
        traceback.print_exc()
        return {"error": f"Query execution failed: {str(e)}"}


# --- 5. FORMAT RESULTS FOR USER ---
def format_results_for_user(query_results: Dict[str, Any], user_query: str) -> str:
    """
    Uses AI to format raw MongoDB results into a beautiful, user-friendly response.
    """
    if "error" in query_results:
        return f"I encountered an error: {query_results['error']}"
    
    results = query_results.get("results", [])
    
    if not results:
        return f"I couldn't find any information for your query about {query_results.get('target_country', 'the specified location')}."
    
    FORMAT_PROMPT = """You are a helpful visa assistant. Format the following database results into a clear, user-friendly response.

<< CODE EXPLANATIONS >>
**Entry Types:**
- SINGL: Single Entry Visa
- DBLNT: Double Entry Visa
- MULTI: Multi-Entry Visa

**Visa Modes:**
- EVIS: eVisa (electronic)
- STKR: Sticker Visa
- VOA: Visa on Arrival
- ETA: Electronic Travel Authorization

**Processing:**
- STAND: Standard (5-7 days)
- EXPRS: Express (2-3 days)
- SUPRX: Super Express (1 day)

**Purpose:**
- TOURS: Tourist
- BUSNS: Business
- STUDT: Student
- WORKS: Work

**Stay Duration:**
- ST14D: 14 Days
- ST30D: 30 Days
- ST90D: 90 Days

**Validity:**
- VV30D: 30 Days
- VV90D: 90 Days
- VV365D: 365 Days (1 Year)

**Stay Window:**
- WIN30: 30 Days
- WIN90: 90 Days
- WIN06: 6 Months

<< USER QUERY >>
{query}

<< QUERY TYPE >>
{query_type}

<< RAW DATABASE RESULTS >>
{results}

<< FORMATTING INSTRUCTIONS >>
1. Convert all codes to full, readable text using the explanations above
2. Use relevant emojis (🎫 💰 📄 ✈️ 🏛️ etc.) to make it visually appealing
3. For costs, show currency symbols and format numbers properly
4. For documents, indicate (Mandatory) or (Optional)
5. For visa options, organize by purpose and present key details clearly
6. Use bullet points for lists
7. **CRITICAL FOR COST QUERIES:** If the `query_type` is `visa_costs`, you MUST follow the detailed cost breakdown format shown in the example below. Each visa option should be a separate block. Do NOT mention the vendor name/code. The cost breakdown must be a nested list.
8. If costs include Decimal128 objects, extract the numeric value

<< VISA COST EXAMPLE (FOLLOW THIS EXACTLY) >>

**For Tourist Visa:**
  🎓 Visa Purpose: Tourist
  ✈️ Visa Entry Type: Multi Entry
  📅 Stay Duration: 30 Days
  🏷️ Visa Type: eVisa
  ⏳ Visa Validity: 90 Days
  ⚙️ Visa Processing Type: Standard
  💰 Cost Involved: 
        Taxable Amount: ₹12,000.00
        Non-Taxable Amount: ₹4,000.00
        Tax Rate: 18%
        Tax Amount: ₹4,760.00
        Cost Before Tax: ₹27,000.00
        Total Cost: ₹32,760.00**

<< FORMATTED RESPONSE >>
"""

    prompt = PromptTemplate(
        template=FORMAT_PROMPT,
        input_variables=["query", "query_type", "results"]
    )
    
    chain = prompt | llm
    
    try:
        # Clean up results for better formatting
        clean_results = json.dumps(results, default=str, indent=2)
        
        response = chain.invoke({
            "query": user_query,
            "query_type": query_results.get("query_type", "general"),
            "results": clean_results
        })
        
        return response.content
        
    except Exception as e:
        print(f"Error formatting results: {e}")
        return f"I found some information but had trouble formatting it: {str(results)[:500]}"


# --- 6. LANGGRAPH STATE & NODES ---
class GraphState(TypedDict):
    """Defines the state of our graph."""
    messages: Annotated[List[BaseMessage], operator.add]
    user_input: str
    query_plan: Dict[str, Any]
    query_results: Dict[str, Any]
    route: str

def router_node(state: GraphState) -> dict:
    """Routes the query to appropriate handler."""
    print("---NODE: ROUTER---")
    messages = state.get('messages', [])
    
    if not messages:
        return {"route": "unhandled", "user_input": ""}
    
    user_input = messages[-1].content
    
    # Simple routing based on keywords
    lower_input = user_input.lower()
    
    if any(word in lower_input for word in ["document", "papers", "required", "need"]):
        route = "document_query"
    elif any(word in lower_input for word in ["age", "old", "child", "adult", "infant"]):
        route = "age_query"
    elif any(word in lower_input for word in ["cost", "price", "fee", "expensive", "cheap"]):
        route = "cost_query"
    elif any(word in lower_input for word in ["visa option", "available", "type of visa"]):
        route = "visa_options_query"
    elif any(word in lower_input for word in ["visa mode","what is", "how does", "explain", "evisa", "sticker"]):
        route = "visa_mode_query"
    else:
        route = "general_query"
    
    print(f"Route: {route}")
    return {"route": route, "user_input": user_input}


def mql_query_node(state: GraphState) -> dict:
    """Generates and executes MQL query using AI."""
    print("---NODE: MQL QUERY GENERATOR---")
    
    user_input = state.get('user_input', '')
    messages = state.get('messages', [])
    
    # Build conversation history
    history = "\n".join([f"{msg.type}: {msg.content}" for msg in messages[:-1]]) if len(messages) > 1 else ""
    
    # Generate query plan
    query_plan = text_to_mql(user_input, history)
    
    # Execute query
    query_results = execute_mql_query(query_plan)
    
    return {
        "query_plan": query_plan,
        "query_results": query_results
    }


def format_response_node(state: GraphState) -> dict:
    """Formats the query results into user-friendly response."""
    print("---NODE: FORMAT RESPONSE---")
    
    query_results = state.get('query_results', {})
    user_input = state.get('user_input', '')
    
    formatted_response = format_results_for_user(query_results, user_input)
    
    final_message = AIMessage(content=formatted_response)
    
    return {"messages": [final_message]}


def unhandled_query_node(state: GraphState) -> dict:
    """Handles queries that don't match any category."""
    print("---NODE: UNHANDLED---")
    response = AIMessage(content="I'm here to help with visa-related questions like documents, costs, age limits, and visa options. How can I assist you?")
    return {"messages": [response]}


# --- 7. BUILD GRAPH ---
workflow = StateGraph(GraphState)

# Add nodes
workflow.add_node("router", router_node)
workflow.add_node("mql_processor", mql_query_node)
workflow.add_node("format_response", format_response_node)
workflow.add_node("unhandled", unhandled_query_node)

# Set entry point
workflow.set_entry_point("router")

# A conditional check in LangGraph to determine whether a message needs routing, True → Go to router_node
def should_route(state: GraphState):
    route = state.get("route", "")
    if route in ["document_query", "age_query", "cost_query", "visa_options_query", "general_query"]:
        return "mql_processor"
    elif route == "visa_mode_query":
        return "mql_processor"  # Can also handle visa mode queries
    return "unhandled"

# Add conditional edges
workflow.add_conditional_edges("router", should_route, {
    "mql_processor": "mql_processor",
    "unhandled": "unhandled"
})

# Connect to formatter
workflow.add_edge("mql_processor", "format_response")
workflow.add_edge("format_response", END)
workflow.add_edge("unhandled", END)

# --- 8. COMPILE & RUN ---
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

print("🤖 AI-Powered Text-to-MQL Visa Chatbot initialized!")
print("💡 Ask me anything about visas, documents, costs, or age limits.")
print("Type 'exit' to quit.\n")

thread_id = str(uuid.uuid4())
config = {"configurable": {"thread_id": thread_id}}

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    
    messages = [HumanMessage(content=user_input)]
    
    try:
        result = app.invoke({"messages": messages}, config=config)
        final_response = result['messages'][-1].content
        print(f"\nBot: {final_response}\n")
    except Exception as e:
        print(f"❌ An error occurred: {e}")
        import traceback
        traceback.print_exc()