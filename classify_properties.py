import argparse, os, sys, re, base64, mimetypes
from pathlib import Path
import pandas as pd

try:
    from PIL import Image
    from PIL.ExifTags import TAGS, GPSTAGS
except ImportError:
    print("Please `pip install Pillow` to use EXIF data feature.", file=sys.stderr)
    Image = None
    GPSTAGS = None

# ================== General Settings ==================

MODEL_NAME = "gpt-4o-mini"  # Fast, cheap, and with vision support

VALID_TYPES = {"building": "Building", "flat": "Flat", "house": "House"}

SYSTEM_PROMPT = (
    "You are a careful vision assistant for real estate images. "
    "Classify the property as exactly one of: Building, Flat, or House. "
    "Then write a clear 1–2 sentence description. "
    "If possible, infer/guess a location hint (city/area) from visible clues only; otherwise return empty string. "
    "Return STRICT JSON with keys: property_type, description, location_hint."
)

USER_INSTRUCTIONS = (
    "Look at the image and respond with JSON ONLY, like:\n"
    '{ "property_type": "House", "description": "…", "location_hint": "…" }\n'
    "Rules:\n"
    "- property_type ∈ {Building, Flat, House}\n"
    "- description: 1–2 sentences, objective\n"
    "- location_hint: short; empty if unsure"
)

# ================== Helper Tools ==================

def guess_location_from_filename(path_or_url: str) -> str:
    name = Path(path_or_url).name.lower()
    name = re.sub(r"\.(jpg|jpeg|png|webp)$", "", name)
    name = name.replace("property", "")
    name = name.replace("_", " ").replace("-", " ")
    words = [w for w in name.split() if w]
    return " ".join(words[:3]) if words else ""

def to_image_part(path_or_url: str):
    """
    Returns the appropriate image representation for an OpenAI message:
    - If URL: return {"type":"image_url", "image_url":{"url": url}}
    - If local file: read it and convert to a base64 data URL.
    """
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        return {"type": "image_url", "image_url": {"url": path_or_url}}
    # Local file
    p = Path(path_or_url)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {path_or_url}")
    mime, _ = mimetypes.guess_type(str(p))
    if mime is None:
        mime = "image/jpeg"
    data = p.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    data_url = f"data:{mime};base64,{b64}"
    return {"type": "image_url", "image_url": {"url": data_url}}

def safe_parse_json(text: str):
    """
    Tries to parse simple JSON from the model's response, even if it's wrapped in a code block.
    """
    import json
    t = text.strip()
    # Remove code block if it exists
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?", "", t, flags=re.IGNORECASE).strip()
        if t.endswith("```"):
            t = t[:-3].strip()
    try:
        return json.loads(t)
    except Exception:
        return None

def get_location_from_exif(image_path: str) -> str:
    """
    Extracts GPS location from image EXIF data and returns it as a 'lat, lon' string.
    Returns an empty string if no GPS data is found or if the file is a URL.
    """
    if not Image or image_path.startswith("http"):
        return ""

    try:
        image = Image.open(image_path)
        exif_data = image._getexif()

        if not exif_data:
            return ""

        geotagging = {}
        for (idx, tag) in TAGS.items():
            if tag == 'GPSInfo':
                if idx in exif_data:
                    for (key, val) in GPSTAGS.items():
                        if key in exif_data[idx]:
                            geotagging[val] = exif_data[idx][key]

        if not geotagging:
            return ""

        lat = geotagging.get('GPSLatitude')
        lon = geotagging.get('GPSLongitude')
        lat_ref = geotagging.get('GPSLatitudeRef')
        lon_ref = geotagging.get('GPSLongitudeRef')

        if lat and lon and lat_ref and lon_ref:
            # Convert from DMS (Degrees, Minutes, Seconds) to decimal
            def to_decimal(dms, ref):
                degrees = dms[0]
                minutes = dms[1] / 60.0
                seconds = dms[2] / 3600.0
                decimal = degrees + minutes + seconds
                if ref in ['S', 'W']:
                    decimal = -decimal
                return decimal

            lat_decimal = to_decimal(lat, lat_ref)
            lon_decimal = to_decimal(lon, lon_ref)

            return f"{lat_decimal:.6f}, {lon_decimal:.6f}"

    except Exception as e:
        # Could be a file not found, or not an image, or no EXIF
        # print(f"Could not read EXIF from {image_path}: {e}", file=sys.stderr)
        return ""
    
    return ""

# ================== OpenAI Vision Call ==================

def call_openai_vision(image_path_or_url: str):
    """
    Returns (property_type, description, location_hint)
    """
    try:
        from openai import OpenAI
    except Exception as e:
        print("Please `pip install openai`", file=sys.stderr)
        raise

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")

    client = OpenAI(api_key=api_key)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": USER_INSTRUCTIONS},
                to_image_part(image_path_or_url),
            ],
        },
    ]

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=0.2,
        max_tokens=300,
    )

    content = resp.choices[0].message.content or ""
    data = safe_parse_json(content) or {}

    # Clean and enforce values
    prop = (data.get("property_type") or "").strip().lower()
    # Normalize the values to the final format
    if prop in VALID_TYPES:
        prop = VALID_TYPES[prop]
    else:
        # Try fuzzy matching
        if "flat" in prop or "apartment" in prop or "condo" in prop:
            prop = "Flat"
        elif "house" in prop or "home" in prop:
            prop = "House"
        elif "building" in prop or prop:
            prop = "Building"
        else:
            prop = "Building"

    desc = (data.get("description") or "").strip()
    loc = (data.get("location_hint") or "").strip()

    return prop, desc, loc

# ================== Entry Point ==================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", default="images", help="Directory containing image files to process")
    ap.add_argument("--out", default="output.xlsx", help="Path for the output file")
    args = ap.parse_args()

    # Check if images directory exists
    images_path = Path(args.images_dir)
    if not images_path.exists():
        print(f"Error: Images directory '{args.images_dir}' does not exist", file=sys.stderr)
        sys.exit(1)

    # Find all image files in the directory
    image_extensions = ['.jpg', '.jpeg', '.png', '.webp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_path.glob(f'*{ext}'))
        image_files.extend(images_path.glob(f'*{ext.upper()}'))

    if not image_files:
        print(f"No image files found in '{args.images_dir}' directory", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(image_files)} image files to process")

    rows = []
    for image_file in image_files:
        src = str(image_file)
        print(f"Processing: {image_file.name}")

        try:
            prop_type, desc, loc = call_openai_vision(src)
        except Exception as e:
            # In case of a failed call: don't stop the whole process
            prop_type, desc, loc = None, None, None
            print(f"[WARN] {src}: {e}", file=sys.stderr)

        if not loc:
            loc = get_location_from_exif(src)
        
        if not loc:
            loc = guess_location_from_filename(src)
        if not prop_type:
            prop_type = "Building"
        if not desc:
            desc = "AI description pending."

        rows.append({
            "image_path_or_url": image_file.name,
            "property_type": prop_type,
            "description": desc,
            "location": loc
        })

    out_df = pd.DataFrame(rows, columns=["image_path_or_url","property_type","description","location"])
    out_df.to_excel(args.out, index=False)
    print(f"Saved {len(out_df)} rows to {args.out}")

if __name__ == "__main__":
    main()
