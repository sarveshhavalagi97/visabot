import os
import uuid
from dotenv import load_dotenv
from pymongo import MongoClient
from thefuzz import process
from typing import TypedDict, Annotated, List, Dict, Any
import operator

# LangChain & LangGraph Imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# --- 1. INITIAL SETUP ---
load_dotenv()

# Connect to MongoDB
client = MongoClient(os.getenv("MONGO_URI"))
db = client['visa_database']

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

country_alias_cache = {}
def get_isocode_from_country_name(country_name: str) -> dict:
    """
    Uses an LLM as an AI-powered normalizer to match user input (like 'USA' or 'America')
    to the official country name stored in the database. Caches results for speed.
    Returns a dict with 'country' and 'isocode' keys, or 'error' key if failed.
    """
    if not country_name:
        return {"error": "Country name is missing."}

    user_input_lower = country_name.lower()

    # Step 1: Check the cache first for immediate results
    if user_input_lower in country_alias_cache:
        print(f"--- CACHE HIT for '{country_name}' ---")
        return country_alias_cache[user_input_lower]

    print(f"--- CACHE MISS for '{country_name}'. Using AI Normalizer... ---")

    try:
        # Step 2: Fetch all official country names from the DB to provide as context.
        countries = list(db.Country.find({}, {"Contents.en-US.Name": 1, "IsoCode2": 1}))
        if not countries:
            return {"error": "No countries found in database."}

        # Create a map of official names to their IsoCode2 for easy lookup later
        official_name_to_data_map = {
            c.get('Contents', {}).get('en-US', {}).get('Name'): c.get('IsoCode2')
            for c in countries if c.get('Contents', {}).get('en-US', {}).get('Name') and c.get('IsoCode2')
        }
        
        if not official_name_to_data_map:
            return {"error": "No valid country data found to build the normalizer list."}

        official_name_list = list(official_name_to_data_map.keys())

        # Step 3: Use the LLM to normalize the user's input against the official list.
        # This prompt is highly constrained to ensure reliable output.
        LLM_NORMALIZER_PROMPT = """You are an intelligent AI assistant whose only task is to identify the correct official country name from a provided list based on a user's potentially informal input.

Analyze the user's input: "{user_input}"

Now, find the single best match for this input from the following list of official country names:
{country_list}

Your response MUST be ONLY the single, exact official country name from the list.
If you cannot find a confident match in the list, you MUST respond with the exact word "None".
Do not add any explanation or punctuation.
"""
        
        prompt = PromptTemplate(
            template=LLM_NORMALIZER_PROMPT,
            input_variables=["user_input", "country_list"]
        )
        
        normalizer_chain = prompt | llm
        
        # We pass the official names as a string, which is robust for prompts.
        normalized_name = normalizer_chain.invoke({
            "user_input": country_name,
            "country_list": "\n".join(official_name_list)
        }).content.strip()

        # Step 4: Process the LLM's response
        if normalized_name != "None" and normalized_name in official_name_to_data_map:
            isocode = official_name_to_data_map[normalized_name]
            result = {"country": normalized_name, "isocode": isocode}
            
            # Important: Store the successful result in the cache
            country_alias_cache[user_input_lower] = result
            
            return result
        else:
            # If the LLM couldn't find a match, we can optionally fall back to fuzzy matching
            # as a last resort, or just return an error.
            return {"error": f"I couldn't recognize '{country_name}' as a valid country."}

    except Exception as e:
        import traceback
        return {"error": f"An AI Normalizer error occurred: {e}\n{traceback.format_exc()}"}


def get_age_rules(country_info: dict) -> str:
    """Fetches visa age limit rules for a specific country."""
    if "error" in country_info:
        return country_info["error"]
    
    isocode = country_info.get("isocode")
    country_name = country_info.get("country", "the specified country")
    
    if not isocode:
        return "Error: Could not determine the country's ISO code."

    rules = db.CountryAgeRules.find_one({"IsoCode2": isocode})
    if not rules:
        return f"I could not find any age-related visa rules for {country_name}."
    
    response = f"Age limits for {country_name}:\n"
    if rules.get('Adult'):
        response += f"- Adult: {rules['Adult']['Start']} to {rules['Adult']['End']} months\n"
    if rules.get('Child'):
        response += f"- Child: {rules['Child']['Start']} to {rules['Child']['End']} months\n"
    if rules.get('Infant'):
        response += f"- Infant: {rules['Infant']['Start']} to {rules['Infant']['End']} months\n"
    return response


def get_required_documents(country_info: dict) -> str:
    """Fetches required documents for a specific country."""
    if "error" in country_info:
        return country_info["error"]
    
    isocode = country_info.get("isocode")
    country_name = country_info.get("country", "the specified country")
    
    if not isocode:
        return "Error: Could not determine the country's ISO code."

    doc_info = db.CountryDocument.find_one({"IsoCode2": isocode})
    if not doc_info or not doc_info.get('Documents'):
        return f"I could not find document requirements for {country_name}."

    doc_list = [
        f"{doc.get('Contents', {}).get('en-US', {}).get('Name', doc.get('Code', 'Unnamed'))} {'(Mandatory)' if doc.get('IsMandatory') else '(Optional)'}"
        for doc in doc_info['Documents']
    ]
    return f"Document requirements for {country_name}:\n- " + "\n- ".join(doc_list)

def get_visa_costs(country_info: dict) -> str:
    """
    Fetches the costs of all available visas for a given country by performing a robust
    aggregation join between VisaSKU and SkuPricing collections.
    """
    if "error" in country_info:
        return country_info["error"]
    
    isocode = country_info.get("isocode")
    country_name = country_info.get("country", "the specified country")
    
    if not isocode:
        return "Error: Could not determine the country's ISO code."

    print(f"Looking up visa costs for IsoCode2: {isocode}")
    
    # Step 1: First, let's verify we have VisaSKU records for this country
    visa_skus = list(db.VisaSKU.find({"IsoCode2": isocode}))
    print(f"Found {len(visa_skus)} VisaSKU records for {isocode}")
    
    if not visa_skus:
        return f"I couldn't find any visa options for {country_name}."
    
    # Step 2: Extract the _id values and convert them to strings
    sku_ids = [str(sku['_id']) for sku in visa_skus]
    print(f"VisaSKU IDs: {sku_ids}")
    
    # DEBUG: Check what SkuId values actually exist in SkuPricing
    sample_pricing = list(db.SkuPricing.find({}, {"SkuId": 1, "_id": 0}).limit(5))
    print(f"Sample SkuId values in SkuPricing collection: {sample_pricing}")
    
    # DEBUG: Try to find ANY SkuPricing record
    all_pricing_count = db.SkuPricing.count_documents({})
    print(f"Total SkuPricing records in collection: {all_pricing_count}")
    
    # Step 3: Try multiple query approaches
    print(f"\nTrying query with $in operator...")
    pricing_records = list(db.SkuPricing.find({"SkuId": {"$in": sku_ids}}))
    print(f"Found {len(pricing_records)} SkuPricing records with $in")
    
    # If $in doesn't work, try individual queries
    if not pricing_records:
        print(f"\n$in query failed. Trying individual queries...")
        pricing_records = []
        for sku_id in sku_ids:
            print(f"Searching for SkuId: '{sku_id}' (type: {type(sku_id)})")
            result = list(db.SkuPricing.find({"SkuId": sku_id}))
            print(f"  Found {len(result)} records")
            if result:
                print(f"  Sample record: {result[0].get('SkuId')}")
            pricing_records.extend(result)
    
    # If still no results, try with ObjectId
    if not pricing_records:
        print(f"\nString queries failed. Trying with ObjectId...")
        from bson import ObjectId
        pricing_records = []
        for sku in visa_skus:
            sku_id_obj = sku['_id']  # This is already an ObjectId
            print(f"Searching for SkuId as ObjectId: {sku_id_obj}")
            result = list(db.SkuPricing.find({"SkuId": sku_id_obj}))
            print(f"  Found {len(result)} records")
            pricing_records.extend(result)
    
    print(f"\nFinal: Found {len(pricing_records)} SkuPricing records total")
    
    if not pricing_records:
        # Let's see what the actual SkuId looks like in the database
        one_pricing = db.SkuPricing.find_one()
        if one_pricing:
            print(f"Sample SkuPricing document: {one_pricing}")
        return f"I couldn't find any pricing information for visas to {country_name}."
    
    # Step 4: Build a map of SkuId -> Primary Vendor Cost
    sku_pricing_map = {}
    for pricing in pricing_records:
        sku_id = str(pricing.get('SkuId'))  # Convert to string for comparison
        vendor_costs = pricing.get('VendorCosts', [])
        
        # Find the primary vendor
        for vendor in vendor_costs:
            if vendor.get('IsPrimary') == True:
                sku_pricing_map[sku_id] = {
                    'cost': vendor.get('TotalCost'),
                    'currency': vendor.get('CurrencyCode'),
                    'vendorCode': vendor.get('Code'),
                    'taxableAmount': vendor.get('TaxableAmount'),
                    'nonTaxableAmount': vendor.get('NonTaxableAmount'),
                    'taxAmount': vendor.get('TaxAmount')
                }
                break
    
    print(f"Found {len(sku_pricing_map)} SKUs with primary vendor pricing")
    
    # Step 5: Combine VisaSKU details with pricing
    response_lines = [f"**Visa costs for {country_name}:**\n"]
    
    for sku in visa_skus:
        sku_id_str = str(sku['_id'])
        
        # Skip if no pricing found for this SKU
        if sku_id_str not in sku_pricing_map:
            print(f"No pricing found for SKU: {sku_id_str}")
            continue
        
        pricing_info = sku_pricing_map[sku_id_str]
        
        # Extract validity codes
        validity_codes = sku.get('ValidityCodes', {})
        purpose = sku.get('PurposeCode', 'N/A')
        entry_type = validity_codes.get('EntryType', 'N/A')
        stay = validity_codes.get('StayDuration', 'N/A')
        mode = validity_codes.get('VisaMode', 'N/A')
        winow = validity_codes.get('StayWindow', 'N/A')
        processing = validity_codes.get('Processing', 'N/A')
        validity = validity_codes.get('Validity', 'N/A')
        
        # Handle Decimal128 conversion for cost
        cost_value = pricing_info.get('cost')
        if cost_value:
            # If it's a Decimal128 object, convert properly
            if hasattr(cost_value, 'to_decimal'):
                cost_str = str(cost_value.to_decimal())
            else:
                cost_str = str(cost_value)
            
            # Format to 2 decimal places
            try:
                cost_float = float(cost_str)
                cost_str = f"{cost_float:.2f}"
            except (ValueError, TypeError):
                cost_str = str(cost_value)
        else:
            cost_str = 'N/A'
        
        currency = pricing_info.get('currency', '')
        
        # Format the output exactly as requested
        details = (
            f"For Purpose: {purpose}, "
            f"Entry: {entry_type}, "
            f"Stay: {stay}, "
            f"Mode: {mode}, "
            f"Stay Window: {winow}, "
            f"Visa processing type: {processing}, "
            f"Visa Validity: {validity}, "
            f"the Visa Cost will be {cost_str} {currency}"
            
        )
        response_lines.append(details)
    
    if len(response_lines) == 1:  # Only header, no results
        return f"I couldn't find any pricing information for visas to {country_name}."
    
    return "\n".join(response_lines)

def check_visa_availability(country_info: dict) -> str:
    """Finds available visa options for a country and formats them as a structured string."""
    if "error" in country_info:
        return country_info["error"]
    
    isocode = country_info.get("isocode")
    country_name = country_info.get("country", "the specified country")
    
    if not isocode:
        return "Error: Could not determine the country's ISO code."
        
    visas = list(db.VisaSKU.find({"IsoCode2": isocode}, limit=5))
    
    if not visas:
        return f"I couldn't find any visa options for {country_name}."

    # --- UPDATED OUTPUT FORMATTING ---
    response_lines = [f"VisaAvailabilityResults for {country_name}:"]
    for visa in visas:
        validity_codes = visa.get('ValidityCodes', {})
        details = (
            f"VisaOption: "
            f"PurposeCode={visa.get('PurposeCode', 'N/A')}; "
            f"EntryType={validity_codes.get('EntryType', 'N/A')}; "
            f"StayDuration={validity_codes.get('StayDuration', 'N/A')}; "
            f"VisaMode={validity_codes.get('VisaMode', 'N/A')}; "
            f"Validity={validity_codes.get('Validity', 'N/A')}; "
            f"StayWindow={validity_codes.get('StayWindow', 'N/A')}; "
            f"Processing={validity_codes.get('Processing', 'N/A')}"
        )
        response_lines.append(details)
        
    return "\n".join(response_lines)

def get_visa_mode_details(visa_mode: str) -> str:
    """Provides a detailed description and steps for a specific visa mode."""
    mode_map = {
        "evisa": "EVIS",
        "sticker visa": "STKR",
        "visa on arrival": "VOA",
        "electronic travel authorization": "ETA"
    }
    mode_code = mode_map.get(visa_mode.lower(), visa_mode.upper())
    
    mode_details = db.VisaMode.find_one({"Code": mode_code})
    if not mode_details:
        return f"I don't have information about a visa mode called '{visa_mode}'."

    content = mode_details['Contents']['en-US']
    response = f"**{content['Name']} ({mode_details['Code']})**\n"
    response += f"{content['Description']}\n\n**Steps:**\n"
    for step in sorted(mode_details.get('Steps', []), key=lambda x: x['Order']):
        response += f"{step['Order']}. {step['Title']['en-US']}: {step['Description']['en-US']}\n"
    return response


class GraphState(TypedDict):
    """Defines the state of our graph."""
    messages: Annotated[List[BaseMessage], operator.add]
    user_input: str
    context: Dict[str, Any]
    route: str
    tool_output: str

def create_country_tool_node(tool_function):
    """
    A factory for creating tool nodes that process one or more countries.
    This version uses an improved, more robust prompt for entity extraction.
    """
    def tool_node(state: GraphState) -> dict:
        print(f"---NODE (Multi-Country Tool): {tool_function.__name__}---")
        messages = state.get('messages', [])
        user_input = state.get('user_input', '')
        context = state.get('context', {})
        
        # --- NEW, MORE ROBUST PROMPT ---
        EXTRACT_COUNTRIES_PROMPT = """You are an expert at identifying the main subject of a user's question, specifically when it refers to one or more countries or geographic locations.

Your task is to analyze the user's question and conversation history to extract the specific country or countries they are asking about.

**Instructions:**
1.  The user might use official names ("United States of America"), abbreviations ("USA"), common names ("America", "UK"), or informal terms ("the States", "the Emirates"). Your job is to recognize all of these as valid locations.
2.  If one or more countries are clearly mentioned, extract them. If multiple countries are mentioned, list them separated by commas.
3.  If no country is mentioned in the latest question, but the conversation history clearly indicates a country context, you MUST output the single word 'context'.
4.  Your output MUST BE ONLY the comma-separated location name(s) or the word 'context'. Do not add any explanation or preamble.

**Conversation History:**
{history}

**User Question:** {input}

**Extracted Location(s):**"""
        
        history = "\n".join([f"{msg.type}: {msg.content}" for msg in messages[:-1]]) if len(messages) > 1 else ""
        prompt = PromptTemplate(template=EXTRACT_COUNTRIES_PROMPT, input_variables=["history", "input"])
        extractor_runnable = prompt | llm
        extracted_text = extractor_runnable.invoke({"history": history, "input": user_input}).content.strip()
        
        print(f"Extracted entities text: '{extracted_text}'")
        
        country_names = []
        if "context" in extracted_text.lower() and len(extracted_text) < 10: # Check to avoid matching 'context' in a sentence
            if context and "country" in context:
                country_names.append(context["country"])
                print(f"Using context: {context['country']}")
            else:
                return {"tool_output": "I am not sure which country you are asking about. Please specify a country."}
        elif not extracted_text:
             return {"tool_output": "I could not identify a country in your question. Please be more specific."}
        else:
            country_names = [name.strip() for name in extracted_text.split(',')]

        # Process each country and collect results
        all_results = []
        last_valid_context = context
        
        for name in country_names:
            # Call the AI Normalizer which is already smart
            target_info = get_isocode_from_country_name(name)
            
            if "error" in target_info:
                all_results.append(f"For '{name}': {target_info['error']}")
                continue

            # Call the specific tool function (e.g., get_age_rules)
            tool_output = tool_function(target_info)
            all_results.append(tool_output)
            last_valid_context = target_info
            
        final_output = "\n\n".join(all_results)
        
        return {"tool_output": final_output, "context": last_valid_context}
    
    return tool_node


def visa_mode_details_node(state: GraphState) -> dict:
    """A dedicated node for the get_visa_mode_details tool."""
    print(f"---NODE (Dedicated): get_visa_mode_details---")
    messages = state.get('messages', [])
    user_input = state.get('user_input', '')
    
    EXTRACT_MODE_PROMPT = """You are an entity extraction expert. From the user's question, identify the visa mode they are asking about (e.g., 'eVisa', 'Sticker Visa', 'Visa on Arrival', 'Electronic Travel Authorization').
Output ONLY the visa mode name, nothing else.

Conversation History:
{history}

User Question: {input}

Visa Mode:"""
    
    history = "\n".join([f"{msg.type}: {msg.content}" for msg in messages[:-1]]) if len(messages) > 1 else ""
    prompt = PromptTemplate(template=EXTRACT_MODE_PROMPT, input_variables=["history", "input"])
    extractor_runnable = prompt | llm
    extracted_mode = extractor_runnable.invoke({"history": history, "input": user_input}).content.strip()
    
    tool_output = get_visa_mode_details(extracted_mode)
    return {"tool_output": tool_output}


def router_node(state: GraphState) -> dict:
    print("---NODE: ROUTER---")
    messages = state.get('messages', [])
    
    if not messages:
        return {"route": "unhandled", "user_input": ""}
    
    user_input = messages[-1].content
    
    ROUTING_PROMPT_TEMPLATE = """You are an expert chatbot routing assistant. Given a user's question, you must classify it into one of the following categories. 
Do not answer the question. Your output must be a single word from the category names below.

<< CATEGORIES >>
document_enquiry: Good for answering questions about required or mandatory documents for a visa for a specific country.
age_rules_enquiry: Good for questions about age limits or age restrictions for a specific country.
visa_costs_enquiry: Good for questions about the cost, price, or fees for a visa for a specific country.
visa_availability_enquiry: Good for broad questions about what visa options are available for a specific country.
visa_mode_details_enquiry: Good for questions that ask for an explanation, definition, steps, or procedure of a visa concept, like 'what is an eVisa' or 'how does visa on arrival work' etc. This is NOT for a specific country.
unhandled: Use this for greetings, conversational filler, or questions you cannot classify.

<< CONVERSATION HISTORY >>
{chat_history}

<< USER QUESTION >>
{input}

<< CATEGORY >>"""
    
    history = "\n".join([f"{msg.type}: {msg.content}" for msg in messages[:-1]]) if len(messages) > 1 else ""
    prompt = PromptTemplate(template=ROUTING_PROMPT_TEMPLATE, input_variables=["chat_history", "input"])
    router_runnable = prompt | llm
    route = router_runnable.invoke({"chat_history": history, "input": user_input}).content.strip()
    
    print(f"Router decision: {route}")
    return {"route": route, "user_input": user_input}


def unhandled_query_node(state: GraphState) -> dict:
    print("---NODE: UNHANDLED QUERY---")
    return {"tool_output": "I'm sorry, I can only help with questions about visa documents, age limits, costs, and availability. How can I assist?"}

def final_response_node(state: GraphState) -> dict:
    """
    This node takes the structured tool output and uses an LLM to generate a
    beautiful, user-friendly final response with proper line-by-line formatting.
    """
    print("---NODE: FINAL RESPONSE (PRESENTER)---")
    tool_output = state.get('tool_output', "I'm sorry, something went wrong. Please try again.")
    
    # If the tool output is an error message, just return it directly.
    if "error" in tool_output.lower() or "i could not" in tool_output.lower():
         final_response = AIMessage(content=tool_output)
         return {"messages": [final_response]}

    PRESENTER_PROMPT_TEMPLATE = """You are a helpful and friendly AI visa assistant. Your job is to take structured, raw data from a tool and reformat it into a beautiful, clear, and user-friendly response.

<< FULL CONTEXT & CODE EXPLANATIONS >>
You MUST use the following explanations to convert short codes into full, readable text.

- EntryType:
  - SINGL: Single Entry Visa (allows a single entry into the country)
  - DBLNT: Double Entry Visa (permits two entries)
  - MULTI: Multi-Entry Visa (allows multiple entries)
- VisaMode:
  - EVIS: eVisa (applied for and issued entirely online)
  - STKR: Sticker Visa (a traditional visa sticker in the passport)
  - VOA: Visa on Arrival (issued to travelers upon arrival at the border/airport)
- Processing:
  - STAND: Standard Processing (typically 5-7 days)
  - EXPRS: Express Processing (faster, around 2-3 days, extra fee)
  - SUPRX: Super Express Processing (urgent, within 1 day, premium cost)
- PurposeCode:
  - TOURS: Tourist Visa (for leisure, sightseeing)
  - BUSNS: Business Visa (for meetings, conferences)
  - STUDT: Student Visa (for academic studies)
  - WORKS: Work Visa (for employment)
- StayDuration:
  - ST14D: 14 Days Stay
  - ST30D: 30 Days Stay
  - ST90D: 90 Days Stay
- Validity:
  - VV30D: 30 Days Validity (from date of issue)
  - VV90D: 90 Days Validity (from date of issue)
  - VV365D: 365 Days Validity (from date of issue)

<< CRITICAL FORMATTING RULES >>
**MANDATORY: Each parameter MUST be on its OWN separate line. Use actual line breaks between EVERY attribute.**
**MANDATORY: Use markdown bold formatting (**text**) for ALL headings and parameter names.**

**FOR VISA AVAILABILITY OR VISA TYPE QUERIES:**
Format EXACTLY like this with each parameter on a new line and bold headings/labels:

**For Tourist Visa:**
  🎓 **Visa Purpose:** Tourist
  ✈️ **Visa Entry Type:** Multi Entry
  📅 **Stay Duration:** 30 Days
  🏷️ **Visa Type:** eVisa
  ⏳ **Visa Validity:** 90 Days
  ⚙️ **Visa Processing Type:** Standard

**For Business Visa:**
  🎓 **Visa Purpose:** Business
  ✈️ **Visa Entry Type:** Single Entry
  📅 **Stay Duration:** 30 Days
  🏷️ **Visa Type:** eVisa
  ⏳ **Visa Validity:** 90 Days
  ⚙️ **Visa Processing Type:** Standard

**FOR VISA COST QUERIES:**
Format EXACTLY like this with each parameter on a new line and bold headings/labels (including the 💰 Total Cost):

**For Tourist Visa:**
  🎓 **Visa Purpose:** Tourist
  ✈️ **Visa Entry Type:** Multi Entry
  📅 **Stay Duration:** 30 Days
  🏷️ **Visa Type:** eVisa
  ⏳ **Visa Validity:** 90 Days
  ⚙️ **Visa Processing Type:** Standard
  💰 **Total Cost:** ₹42760.00

**For Business Visa:**
  🎓 **Visa Purpose:** Business
  ✈️ **Visa Entry Type:** Single Entry
  📅 **Stay Duration:** 30 Days
  🏷️ **Visa Type:** eVisa
  ⏳ **Visa Validity:** 90 Days
  ⚙️ **Visa Processing Type:** Standard
  💰 **Total Cost:** ₹42760.00

**FOR AGE LIMIT QUERIES:**
Format EXACTLY like this with each age category on a new line:

👶 **For infants,** the age limit is 0 to 36 months.
🧒 **For children,** the age limit is 0 to 251 months.
👨‍🦰 **For adults,** the age limit is 252 to 720 months.

<< ADDITIONAL INSTRUCTIONS >>
1. Always add a blank line between different visa types (e.g., between Tourist Visa and Business Visa sections)
2. Use proper indentation (2 spaces) for each attribute under a visa type heading
3. Convert ALL short codes into their full, user-friendly text
4. Use emojis consistently as shown in the examples
5. Be conversational and friendly in your tone
6. If there are multiple visa options, list each one with its own heading
7. CRITICAL: Use markdown bold syntax (**text**) for all headings like "For Tourist Visa:" and all parameter names like "Visa Purpose:", "Visa Entry Type:", etc.

<< DATA TO FORMAT >>
User's Question: {user_input}

Raw Tool Data:
{raw_data}

<< YOUR FORMATTED RESPONSE >>
Remember: 
- EACH attribute MUST be on a NEW LINE
- ALL headings and parameter names MUST be in BOLD using **text** syntax
- Do not put multiple attributes on the same line
"""

    prompt = PromptTemplate(
        template=PRESENTER_PROMPT_TEMPLATE,
        input_variables=["user_input", "raw_data"],
    )
    
    presenter_chain = prompt | llm
    
    user_input = state['user_input']
    formatted_content = presenter_chain.invoke({
        "user_input": user_input,
        "raw_data": tool_output
    }).content
    
    # Post-process to ensure proper formatting and bold text
    formatted_content = ensure_proper_formatting(formatted_content)
    
    final_response = AIMessage(content=formatted_content)
    return {"messages": [final_response]}


def ensure_proper_formatting(text: str) -> str:
    """
    Post-processes LLM output to guarantee:
    1. Proper line breaks for all attribute lines
    2. Bold formatting for headings and parameter names
    This is a safety net in case the LLM doesn't follow formatting instructions perfectly.
    """
    import re
    
    # Define emoji patterns that should always start a new line
    emoji_patterns = [
        '🎓', '✈️', '📅', '🏷️', '⏳', '⚙️', '💰',  # Visa attributes
        '👶', '🧒', '👨‍🦰'  # Age categories
    ]
    
    # For each emoji, ensure it starts on a new line (unless it's already at the start)
    for emoji in emoji_patterns:
        # Add newline before emoji if it's not already preceded by a newline or start of string
        text = re.sub(f'([^\n])({re.escape(emoji)})', r'\1\n  \2', text)
    
    # Ensure "For [Visa Type]:" headings are properly separated and bold
    text = re.sub(r'([^\n])(For [A-Z][a-z]+ Visa:)', r'\1\n\n\2', text)
    text = re.sub(r'For ([A-Z][a-z]+ Visa:)', r'**For \1**', text)
    
    # Make parameter names bold if they aren't already
    parameter_names = [
        'Visa Purpose:', 'Visa Entry Type:', 'Stay Duration:', 
        'Visa Type:', 'Visa Validity:', 'Visa Processing Type:', 
        'Total Cost:', 'Entry Type:', 'Processing Type:'
    ]
    
    for param in parameter_names:
        # Only bold if not already bold
        text = re.sub(f'(?<!\*)({re.escape(param)})(?!\*)', r'**\1**', text)
    
    # Bold age category phrases if not already bold
    text = re.sub(r'(?<!\*)(For infants,)(?!\*)', r'**\1**', text)
    text = re.sub(r'(?<!\*)(For children,)(?!\*)', r'**\1**', text)
    text = re.sub(r'(?<!\*)(For adults,)(?!\*)', r'**\1**', text)
    
    # Clean up any excessive newlines (more than 2 consecutive)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Ensure proper indentation for attributes (2 spaces after newline before emoji)
    for emoji in emoji_patterns:
        text = re.sub(f'\n{re.escape(emoji)}', f'\n  {emoji}', text)
    
    # Remove any leading/trailing whitespace
    text = text.strip()
    
    return text


# def final_response_node(state: GraphState) -> dict:
#     print("---NODE: FINAL RESPONSE---")
#     tool_output = state.get('tool_output', "I'm sorry, something went wrong. Please try again.")
#     final_response = AIMessage(content=tool_output)
#     return {"messages": [final_response]}

# def final_response_node(state: GraphState) -> dict:
#     """
#     This node takes the structured tool output and uses an LLM to generate a
#     beautiful, user-friendly final response with proper line-by-line formatting.
#     """
#     print("---NODE: FINAL RESPONSE (PRESENTER)---")
#     tool_output = state.get('tool_output', "I'm sorry, something went wrong. Please try again.")
    
#     # If the tool output is an error message, just return it directly.
#     if "error" in tool_output.lower() or "i could not" in tool_output.lower():
#          final_response = AIMessage(content=tool_output)
#          return {"messages": [final_response]}

#     PRESENTER_PROMPT_TEMPLATE = """You are a helpful and friendly AI visa assistant. Your job is to take structured, raw data from a tool and reformat it into a beautiful, clear, and user-friendly response.

# << FULL CONTEXT & CODE EXPLANATIONS >>
# You MUST use the following explanations to convert short codes into full, readable text.

# - EntryType:
#   - SINGL: Single Entry Visa (allows a single entry into the country)
#   - DBLNT: Double Entry Visa (permits two entries)
#   - MULTI: Multi-Entry Visa (allows multiple entries)
# - VisaMode:
#   - EVIS: eVisa (applied for and issued entirely online)
#   - STKR: Sticker Visa (a traditional visa sticker in the passport)
#   - VOA: Visa on Arrival (issued to travelers upon arrival at the border/airport)
# - Processing:
#   - STAND: Standard Processing (typically 5-7 days)
#   - EXPRS: Express Processing (faster, around 2-3 days, extra fee)
#   - SUPRX: Super Express Processing (urgent, within 1 day, premium cost)
# - PurposeCode:
#   - TOURS: Tourist Visa (for leisure, sightseeing)
#   - BUSNS: Business Visa (for meetings, conferences)
#   - STUDT: Student Visa (for academic studies)
#   - WORKS: Work Visa (for employment)
# - StayDuration:
#   - ST14D: 14 Days Stay
#   - ST30D: 30 Days Stay
#   - ST90D: 90 Days Stay
# - Validity:
#   - VV30D: 30 Days Validity (from date of issue)
#   - VV90D: 90 Days Validity (from date of issue)
#   - VV365D: 365 Days Validity (from date of issue)

# << CRITICAL FORMATTING INSTRUCTIONS >>
# 1. Read the user's original question to understand their intent.
# 2. Analyze the provided raw data.
# 3. **EACH attribute MUST be on a NEW LINE.** Use "\\n" explicitly between each line.
# 4. For visa cost listings or visa types listings, format EXACTLY like this (each line separated by \\n):

# ---START EXAMPLE FORMAT---
# Here are the visa costs for India:

# Tourist Visa:
#   🎓 Visa Purpose: Tourist
#   ✈️ Visa Entry Type: Single Entry
#   📅 Stay Duration: 30 Days
#   🏷️ Visa Type: eVisa
#   ⏳ Visa Validity: 90 Days
#   ⚙️ Visa Processing Type: Standard
#   💰 Total Cost: ₹42760.00
  
# Business Visa:
#     💼 Visa Purpose: Business Visa
#     🚪 Visa Entry Type: Double Entry Visa
#     📅 Stay Duration: 90 Days Stay
#     🏷️ Visa Type: Sticker Visa
#     ⏳ Visa Validity: 365 Days Validity
#     ⚙️ Visa Processing Type: Standard Processing
    
# ---END EXAMPLE FORMAT---

# 5. For age limit queries, format EXACTLY like this (each line separated by \\n):

# ---START EXAMPLE FORMAT---
# For India, the age limits are as follows:

# 👶 For infants, the age limit is 0 to 46 months.
# 🧒 For children, the age limit is 0 to 210 months.
# 👨‍🦰 For adults, the age limit is 226 to 790 months.
# ---END EXAMPLE FORMAT---

# 6. You MUST use relevant emojis to make the response visually appealing.
# 7. Convert all short codes into their full, user-friendly text based on the explanations above.
# 8. Phrase the response in a natural, conversational, and helpful tone.
# 9. **NEVER put multiple attributes on the same line. Each attribute gets its own line.**

# << DATA TO FORMAT >>
# User's Question: {user_input}
# Raw Tool Data:
# {raw_data}

# << FINAL FORMATTED RESPONSE >>
# """

#     prompt = PromptTemplate(
#         template=PRESENTER_PROMPT_TEMPLATE,
#         input_variables=["user_input", "raw_data"],
#     )
    
#     presenter_chain = prompt | llm
    
#     user_input = state['user_input']
#     formatted_content = presenter_chain.invoke({
#         "user_input": user_input,
#         "raw_data": tool_output
#     }).content
    
#     final_response = AIMessage(content=formatted_content)
#     return {"messages": [final_response]}


# --- 5. LANGGRAPH GRAPH DEFINITION & WIRING ---
workflow = StateGraph(GraphState)

# Create nodes using factories or dedicated functions
document_node = create_country_tool_node(get_required_documents)
age_rules_node = create_country_tool_node(get_age_rules)
visa_costs_node = create_country_tool_node(get_visa_costs)
visa_availability_node = create_country_tool_node(check_visa_availability)

# Add all nodes to the graph
workflow.add_node("router", router_node)
workflow.add_node("document_enquiry", document_node)
workflow.add_node("age_rules_enquiry", age_rules_node)
workflow.add_node("visa_costs_enquiry", visa_costs_node)
workflow.add_node("visa_availability_enquiry", visa_availability_node)
workflow.add_node("visa_mode_details_enquiry", visa_mode_details_node)
workflow.add_node("unhandled_query", unhandled_query_node)
workflow.add_node("final_response_generator", final_response_node)

workflow.set_entry_point("router")


def should_route(state: GraphState):
    route = state.get("route", "").lower()
    if "document" in route:
        return "document_enquiry"
    if "age" in route:
        return "age_rules_enquiry"
    if "cost" in route:
        return "visa_costs_enquiry"
    if "availability" in route:
        return "visa_availability_enquiry"
    if "mode_details" in route:
        return "visa_mode_details_enquiry"
    return "unhandled_query"


workflow.add_conditional_edges("router", should_route, {
    "document_enquiry": "document_enquiry",
    "age_rules_enquiry": "age_rules_enquiry",
    "visa_costs_enquiry": "visa_costs_enquiry",
    "visa_availability_enquiry": "visa_availability_enquiry",
    "visa_mode_details_enquiry": "visa_mode_details_enquiry",
    "unhandled_query": "unhandled_query",
})

# All tool nodes lead to the final response generator
workflow.add_edge("document_enquiry", "final_response_generator")
workflow.add_edge("age_rules_enquiry", "final_response_generator")
workflow.add_edge("visa_costs_enquiry", "final_response_generator")
workflow.add_edge("visa_availability_enquiry", "final_response_generator")
workflow.add_edge("visa_mode_details_enquiry", "final_response_generator")
workflow.add_edge("unhandled_query", "final_response_generator")
workflow.add_edge("final_response_generator", END)

# --- 6. COMPILE & RUN ---
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# print("Chatbot initialized with Full LangGraph architecture. Type 'exit' to quit.")
# thread_id = str(uuid.uuid4())
# config = {"configurable": {"thread_id": thread_id}}
# print(f"Using conversation thread_id: {thread_id}")

# # Initialize context as empty dict
# initial_state = {
#     "messages": [],
#     "user_input": "",
#     "context": {},
#     "route": "",
#     "tool_output": ""
# }

# while True:
#     user_input = input("You: ")
#     if user_input.lower() in ["exit", "quit"]:
#         break
    
#     messages = [HumanMessage(content=user_input)]
    
#     try:
#         result = app.invoke({"messages": messages}, config=config)
#         final_response = result['messages'][-1].content
#         print(f"Bot: {final_response}")
#     except Exception as e:
#         print(f"An error occurred: {e}")
#         import traceback
#         traceback.print_exc()

# ADD THIS NEW FUNCTION AT THE END OF visachatbot1.py

def get_chatbot_app():
    """
    Factory function to create and compile the LangGraph chatbot application.
    This makes the chatbot app reusable and importable.
    """
    # --- 5. LANGGRAPH GRAPH DEFINITION & WIRING ---
    workflow = StateGraph(GraphState)

    # Create nodes using factories or dedicated functions
    document_node = create_country_tool_node(get_required_documents)
    age_rules_node = create_country_tool_node(get_age_rules)
    visa_costs_node = create_country_tool_node(get_visa_costs)
    visa_availability_node = create_country_tool_node(check_visa_availability)

    # Add all nodes to the graph
    workflow.add_node("router", router_node)
    workflow.add_node("document_enquiry", document_node)
    workflow.add_node("age_rules_enquiry", age_rules_node)
    workflow.add_node("visa_costs_enquiry", visa_costs_node)
    workflow.add_node("visa_availability_enquiry", visa_availability_node)
    workflow.add_node("visa_mode_details_enquiry", visa_mode_details_node)
    workflow.add_node("unhandled_query", unhandled_query_node)
    workflow.add_node("final_response_generator", final_response_node)

    workflow.set_entry_point("router")

    def should_route(state: GraphState):
        route = state.get("route", "").lower()
        if "document" in route:
            return "document_enquiry"
        if "age" in route:
            return "age_rules_enquiry"
        if "cost" in route:
            return "visa_costs_enquiry"
        if "availability" in route:
            return "visa_availability_enquiry"
        if "mode_details" in route:
            return "visa_mode_details_enquiry"
        return "unhandled_query"

    workflow.add_conditional_edges("router", should_route, {
        "document_enquiry": "document_enquiry",
        "age_rules_enquiry": "age_rules_enquiry",
        "visa_costs_enquiry": "visa_costs_enquiry",
        "visa_availability_enquiry": "visa_availability_enquiry",
        "visa_mode_details_enquiry": "visa_mode_details_enquiry",
        "unhandled_query": "unhandled_query",
    })

    # All tool nodes lead to the final response generator
    workflow.add_edge("document_enquiry", "final_response_generator")
    workflow.add_edge("age_rules_enquiry", "final_response_generator")
    workflow.add_edge("visa_costs_enquiry", "final_response_generator")
    workflow.add_edge("visa_availability_enquiry", "final_response_generator")
    workflow.add_edge("visa_mode_details_enquiry", "final_response_generator")
    workflow.add_edge("unhandled_query", "final_response_generator")
    workflow.add_edge("final_response_generator", END)
    
    # --- COMPILE THE GRAPH WITH MEMORY ---
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    return app