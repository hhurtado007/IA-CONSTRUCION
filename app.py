import base64
import io
import requests
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
import os

app = Flask(__name__, static_folder='.', static_url_path='/')
LM_STUDIO_URL = os.getenv(
    'LM_STUDIO_URL',
    'http://127.0.0.1:1234/v1/chat/completions'
)
LM_STUDIO_MODEL = os.getenv('LM_STUDIO_MODEL', 'qwen3-vl-8b-instruct')
LM_STUDIO_MAX_IMAGE_DIMENSION = 1024

@app.route('/')
def index():
    return send_from_directory(app.root_path, 'index.html')

@app.route('/convert', methods=['POST'])
def convert_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    image_data = file.read()
    try:
        with Image.open(io.BytesIO(image_data)) as image:
            mime_type = Image.MIME.get(image.format)
            if mime_type is None:
                return jsonify({'error': 'The uploaded image format is not supported'}), 415

            if max(image.size) > LM_STUDIO_MAX_IMAGE_DIMENSION:
                image.thumbnail((LM_STUDIO_MAX_IMAGE_DIMENSION,) * 2)
                resized_image = io.BytesIO()
                image.save(resized_image, format=image.format)
                image_data = resized_image.getvalue()
    except (OSError, ValueError):
        return jsonify({'error': 'The uploaded file is not a valid image'}), 400

    payload = {
        'model': LM_STUDIO_MODEL,
        'max_tokens': 512,
        'messages': [
            {
                'role': 'user',
                'content': [
                    {
                        'type': 'text',
                        'text': 'Convert this image to compact ASCII art, at most 80 columns wide and 40 lines tall. Return only the ASCII art as plain text.'
                    },
                    {
                        'type': 'image_url',
                        'image_url': {
                            'url': f'data:{mime_type};base64,{base64.b64encode(image_data).decode("ascii")}'
                        }
                    }
                ]
            }
        ]
    }
    
    try:
        response = requests.post(LM_STUDIO_URL, json=payload, timeout=(10, 300))
        response.raise_for_status()
    except requests.Timeout:
        return jsonify({
            'error': 'LM Studio tardó más de 300 segundos. Prueba con una imagen más pequeña o revisa el rendimiento del modelo.'
        }), 504
    except requests.HTTPError as e:
        detail = e.response.text.strip() if e.response is not None else str(e)
        status_code = e.response.status_code if e.response is not None else 502
        if 'ErrorOutOfDeviceMemory' in detail or 'OutOfMemory' in detail:
            return jsonify({
                'error': (
                    'LM Studio agotó la memoria de la GPU. Prueba con una imagen más pequeña '
                    'o descarga otros modelos para liberar VRAM. '
                    f'Detalle: {detail[:500]}'
                )
            }), 503
        return jsonify({
            'error': f'LM Studio rechazó la solicitud (HTTP {status_code}): {detail[:1000]}'
        }), 502
    except requests.RequestException as e:
        return jsonify({'error': f'LM Studio request failed: {e}'}), 502

    try:
        ascii_art = response.json()['choices'][0]['message']['content']
    except (ValueError, KeyError, IndexError, TypeError):
        return jsonify({'error': 'LM Studio returned an unexpected response'}), 502

    if not isinstance(ascii_art, str):
        return jsonify({'error': 'LM Studio returned an unexpected response'}), 502

    prompt_3d = generate_prompt_from_ascii(ascii_art)
    return jsonify({
        'ascii_art': ascii_art,
        'prompt_3d': prompt_3d
    })

def generate_prompt_from_ascii(text):
    # Analiza el contenido del texto ASCII para generar un prompt descriptivo.
    
    # Busca palabras clave como "BAÑO", "SALA", "BODEGA", etc.
    keywords = [
        "BAÑO", "SALA", "BODEGA", "EXHIBICIÓN", "FOSA", "RAMPA HIDRÁULICA",
        "CLIENTE", "TECHO", "PARED", "PUERTA", "VENTANA"
    ]
    
    # Detecta palabras clave
    detected_keywords = []
    for keyword in keywords:
        if keyword.lower() in text.lower():
            detected_keywords.append(keyword)
    
    # Genera el prompt basado en lo detectado
    prompt = f"3D model of an architectural plan. "
    prompt += "The plan includes: "
    if detected_keywords:
        prompt += ", ".join(detected_keywords) + ". "
    else:
        prompt += "generic rooms with walls, doors, and windows. "
    
    # Añade detalles generales
    prompt += "Realistic textures, accurate dimensions, professional architectural style, clean lines, modern materials."
    
    return prompt

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
