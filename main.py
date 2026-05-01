from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision import models, transforms
from PIL import Image
import io

disease_info = {
    0: {
        "name": "Eczema",
        "risk": "low",
        "description": "Inflamație a pielii care provoacă mâncărime și roșeață.",
        "recommendation": "Folosește creme hidratante și evită iritanții."
    },
    1: {
        "name": "Viral Infection (Warts/Molluscum)",
        "risk": "medium",
        "description": "Infecții virale ale pielii.",
        "recommendation": "Consultă un dermatolog."
    },
    2: {
        "name": "Melanoma",
        "risk": "high",
        "description": "Formă gravă de cancer de piele.",
        "recommendation": "Consultă URGENT un dermatolog!"
    },
    3: {
        "name": "Atopic Dermatitis",
        "risk": "low",
        "description": "Afecțiune cronică a pielii.",
        "recommendation": "Hidratare constantă."
    },
    4: {
        "name": "Basal Cell Carcinoma",
        "risk": "high",
        "description": "Cancer de piele cu evoluție lentă.",
        "recommendation": "Consultă medicul."
    },
    5: {
        "name": "Melanocytic Nevi",
        "risk": "low",
        "description": "Alunițe benigne.",
        "recommendation": "Monitorizare."
    },
    6: {
        "name": "Benign Keratosis",
        "risk": "low",
        "description": "Leziuni benigne.",
        "recommendation": "Nu necesită tratament urgent."
    },
    7: {
        "name": "Psoriasis / Lichen Planus",
        "risk": "medium",
        "description": "Afecțiuni inflamatorii.",
        "recommendation": "Consult dermatolog."
    },
    8: {
        "name": "Seborrheic Keratosis",
        "risk": "low",
        "description": "Tumori benigne.",
        "recommendation": "Fără risc major."
    },
    9: {
        "name": "Fungal Infection",
        "risk": "medium",
        "description": "Infecții fungice.",
        "recommendation": "Tratament antifungic."
    }
}

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cpu")

model = models.efficientnet_b0(weights=None)
model.classifier[1] = torch.nn.Linear(1280, 10)

model.load_state_dict(torch.load("skin_model.pth", map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)

        top3_probs, top3_indices = torch.topk(probs, 3)

    results = []

    for i in range(3):
        idx = top3_indices[0][i].item()
        conf = top3_probs[0][i].item()
        info = disease_info[idx]

        results.append({
            "class": idx,
            "confidence": conf,
            "name": info["name"],
            "risk": info["risk"],
            "description": info["description"],
            "recommendation": info["recommendation"]
        })

    return {
        "top3": results
    }