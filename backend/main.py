from fastapi import FastAPI, UploadFile, File, HTTPException, Body, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from rembg import remove, new_session
import uuid
import os
import datetime
from dotenv import load_dotenv
from pydantic import BaseModel, EmailStr
from motor.motor_asyncio import AsyncIOMotorClient
from passlib.context import CryptContext
from jose import JWTError, jwt
from typing import Optional
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

load_dotenv()

app = FastAPI(title="AI Background Remover API")

# --- AI Model Setup ---
# Pre-load sessions for better performance
MODELS = {
    "standard": new_session("u2net"),
    "high": new_session("isnet-general-use")
}

# --- Security Setup ---
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key-for-dev")
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24 * 7 # 1 week

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[datetime.timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.datetime.utcnow() + expires_delta
    else:
        expire = datetime.datetime.utcnow() + datetime.timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

# --- Database Setup ---
MONGODB_URL = os.getenv("DATABASE_URL")
client = None
db = None
activity_logs = [] # Store last 2 logs

def add_log(event: str, details: str):
    log_entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "event": event,
        "details": details
    }
    activity_logs.append(log_entry)
    if len(activity_logs) > 2:
        activity_logs.pop(0)

if MONGODB_URL:
    try:
        client = AsyncIOMotorClient(MONGODB_URL)
        db = client.get_database("ai_remover")
        print("Connected to MongoDB Atlas")
    except Exception as e:
        print(f"MongoDB Connection Error: {e}")

# --- Models ---
class NewsletterSub(BaseModel):
    email: EmailStr

class UserBase(BaseModel):
    email: EmailStr

class UserCreate(UserBase):
    password: str

class UserLogin(UserBase):
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class GoogleLogin(BaseModel):
    credential: str

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app.mount("/outputs", StaticFiles(directory=UPLOAD_DIR), name="outputs")

@app.get("/")
async def root():
    return {"message": "AI Background Remover API is running"}

@app.post("/remove-bg")
async def remove_bg(file: UploadFile = File(...), quality: str = "best"):
    print(f"Received file: {file.filename}, type: {file.content_type}, quality: {quality}")
    add_log("removal_started", f"File: {file.filename} ({quality})")
    try:
        if not file.content_type.startswith("image/"):
            add_log("removal_failed", f"Invalid type: {file.content_type}")
            raise HTTPException(status_code=400, detail="File must be an image")

        input_bytes = await file.read()
        
        # Use better model and alpha matting for "best" quality
        if quality == "best":
            output_bytes = remove(
                input_bytes,
                session=MODELS["high"],
                alpha_matting=True,
                alpha_matting_foreground_threshold=240,
                alpha_matting_background_threshold=10,
                alpha_matting_erode_size=10
            )
        else:
            output_bytes = remove(
                input_bytes,
                session=MODELS["standard"]
            )

        file_id = f"{uuid.uuid4()}.png"
        file_path = os.path.join(UPLOAD_DIR, file_id)

        with open(file_path, "wb") as f:
            f.write(output_bytes)

        add_log("removal_success", f"Processed: {file_id}")
        backend_url = os.getenv("BACKEND_URL", "http://127.0.0.1:5001")
        return {
            "url": f"{backend_url}/outputs/{file_id}",
            "filename": file_id
        }
    except Exception as e:
        import traceback
        print(f"Error: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/newsletter")
async def subscribe_newsletter(sub: NewsletterSub):
    try:
        email = sub.email.lower().strip()
        
        # Check for duplicates if DB is connected
        if db is not None:
            existing = await db.newsletter.find_one({"email": email})
            if existing:
                raise HTTPException(status_code=400, detail="Email already subscribed")
            
            await db.newsletter.insert_one({
                "email": email,
                "created_at": datetime.datetime.utcnow()
            })
        else:
            # Fallback for local dev without DB
            print(f"Newsletter Subscription (No DB): {email}")
            # Here you could save to a local file or just mock success
        
        return {"message": "Subscribed successfully"}
    except HTTPException as he:
        raise he
    except Exception as e:
        print(f"Newsletter Error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

# --- Auth Endpoints ---

@app.post("/api/auth/register", response_model=Token)
async def register(user: UserCreate):
    if db is None:
        raise HTTPException(status_code=503, detail="Database not connected")
    
    existing_user = await db.users.find_one({"email": user.email.lower()})
    if existing_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    hashed_password = get_password_hash(user.password)
    new_user = {
        "email": user.email.lower(),
        "password": hashed_password,
        "created_at": datetime.datetime.utcnow()
    }
    
    await db.users.insert_one(new_user)
    
    access_token = create_access_token(data={"sub": user.email.lower()})
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/api/auth/login", response_model=Token)
async def login(user: UserLogin):
    if db is None:
        # Mock login for development if no DB is connected
        print(f"Mock Login (No DB): {user.email}")
        access_token = create_access_token(data={"sub": user.email.lower()})
        return {"access_token": access_token, "token_type": "bearer"}

    db_user = await db.users.find_one({"email": user.email.lower()})
    if not db_user or not verify_password(user.password, db_user["password"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    
    access_token = create_access_token(data={"sub": user.email.lower()})
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/api/auth/google", response_model=Token)
async def google_auth(data: GoogleLogin):
    try:
        # Verify the Google token
        idinfo = id_token.verify_oauth2_token(data.credential, google_requests.Request(), GOOGLE_CLIENT_ID)
        
        email = idinfo['email'].lower()
        
        if db is not None:
            user = await db.users.find_one({"email": email})
            if not user:
                # Create user if doesn't exist
                new_user = {
                    "email": email,
                    "created_at": datetime.datetime.utcnow(),
                    "google_auth": True
                }
                await db.users.insert_one(new_user)
        
        access_token = create_access_token(data={"sub": email})
        return {"access_token": access_token, "token_type": "bearer"}
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Google token")
    except Exception as e:
        print(f"Google Auth Error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/api/logs")
async def get_logs():
    return {"logs": activity_logs[::-1]} # Return newest first

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5001)
