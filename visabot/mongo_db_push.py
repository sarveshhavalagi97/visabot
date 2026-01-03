import os
import json
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, OperationFailure, BulkWriteError

MONGO_URI = "mongodb+srv://sarvesh1997:Parthi2025@cluster0.zodiqdj.mongodb.net/?appName=Cluster0"
DB_NAME = "visa_database"
FOLDER_PATH = "visa_collections"

def test_connection():
    """Test MongoDB connection before proceeding"""
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        client.admin.command('ismaster')
        print("✅ MongoDB connection successful!")
        return True
    except OperationFailure as e:
        print(f"❌ Authentication failed: {e}")
        return False
    except ConnectionFailure as e:
        print(f"❌ Connection failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False
    finally:
        client.close()

def load_json_files_to_mongo():
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=10000)
        db = client[DB_NAME]
        
        db.command('ping')
        print(f"✅ Connected to MongoDB database: {DB_NAME}")

        files = os.listdir(FOLDER_PATH)
        print(f"📂 Found files: {files}")

        for filename in files:
            if filename.endswith(".json"):
                file_path = os.path.join(FOLDER_PATH, filename)
                collection_name = os.path.splitext(filename)[0]
                collection = db[collection_name]

                print(f"📥 Processing file: {filename} → Collection: {collection_name}")

                with open(file_path, "r", encoding="utf-8") as file:
                    try:
                        data = json.load(file)
                    except json.JSONDecodeError as e:
                        print(f"❌ JSON decode error in {filename}: {e}")
                        continue

                if isinstance(data, list):
                    if data:
                        try:
                            # Try to insert many, handle duplicates
                            result = collection.insert_many(data, ordered=False)
                            print(f"✅ Inserted {len(result.inserted_ids)} documents into '{collection_name}'")
                        except BulkWriteError as e:
                            # Handle duplicate key errors gracefully
                            inserted_count = len(e.details['writeErrors'])
                            total_documents = len(data)
                            successful_inserts = total_documents - inserted_count
                            print(f"⚠️ Inserted {successful_inserts}/{total_documents} documents into '{collection_name}'")
                            print(f"💡 {inserted_count} documents were duplicates and skipped")
                    else:
                        print(f"⚠️ {filename} is empty.")
                elif isinstance(data, dict):
                    try:
                        collection.insert_one(data)
                        print(f"✅ Inserted 1 document into '{collection_name}'")
                    except Exception as e:
                        if "duplicate key" in str(e):
                            print(f"⚠️ Document already exists in '{collection_name}', skipping")
                        else:
                            raise e
                else:
                    print(f"⚠️ Unsupported JSON format in {filename}")

        print("🎉 Done processing all JSON files.")
        
    except OperationFailure as e:
        print(f"❌ Authentication failed: {e}")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    if test_connection():
        load_json_files_to_mongo()
    else:
        print("🔴 Cannot proceed due to connection issues.")