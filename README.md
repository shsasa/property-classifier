# Property Classification Tool

An AI-powered tool to classify property images into Building, Flat, or House categories with automatic description generation.

## Features

- Classifies property images using OpenAI's GPT-4o-mini model
- Generates descriptive text for each property
- Extracts location information from:
  - Visual clues in the image
  - GPS EXIF data
  - Filename analysis
- Exports results to Excel format

## Requirements

```bash
pip install openai pillow pandas openpyxl
```

## Setup

1. Get an OpenAI API key from [OpenAI](https://platform.openai.com/)
2. Set the API key as environment variable:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```

## Usage

1. Place your property images in a folder called `images`
2. Run the script:
   ```bash
   python3 classify_properties.py
   ```
3. Results will be saved to `output.xlsx`

## Options

- `--images_dir`: Specify different images directory (default: "images")
- `--out`: Specify different output file (default: "output.xlsx")

Example:
```bash
python3 classify_properties.py --images_dir /path/to/images --out results.xlsx
```

## Output Format

The tool generates an Excel file with the following columns:
- `image_path_or_url`: Name of the processed image file
- `property_type`: Classification result (Building, Flat, or House)
- `description`: AI-generated description of the property
- `location`: Extracted or inferred location information

## License

This project is open source and available under the MIT License.
