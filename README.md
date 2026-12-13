# ¿Quién es ese Pokémon?

Le das una imagen y te dice qué Pokémon es. Reconoce 1025 especies y funciona en
un ordenador normal, sin tarjeta gráfica.

```
$ uv run python -m llm_pytorch.predict seedot.jpeg
seedot.jpeg
  seedot               99.2%
  kricketot            0.0%
  fidough              0.0%
```

## Instalación

Necesitas [uv](https://docs.astral.sh/uv/). Dentro de la carpeta del proyecto:

```bash
uv sync
```

## Preparar el modelo

El modelo entrenado y las ilustraciones no vienen incluidos.

1. Pon una ilustración de cada Pokémon en `data/small_images`, con fondo
   transparente y su número de Pokédex como nombre: `001.png` … `1025.png`.
2. Descarga las imágenes de validación:

   ```bash
   uv run python -m llm_pytorch.download_val
   ```

3. Entrena (unos 17 minutos en un portátil de 8 hilos):

   ```bash
   uv run python -m llm_pytorch.training
   ```

## Uso

```bash
uv run python -m llm_pytorch.predict imagen.png
```

Acepta varias imágenes a la vez, en JPG, PNG, WEBP, AVIF, GIF, HEIC, SVG y otros
formatos. Si la imagen tiene fondo, lo quita sola.

## Resultados

| Prueba | Acierto |
|---|---|
| Renders de Pokémon HOME, sin fondo (1025 imágenes) | 86,4 % |
| Renders pegados sobre escenarios del juego (300 imágenes) | 85,3 % |

Funciona mejor con ilustraciones de un solo Pokémon. Con sprites pixelados falla
más, y no se ha medido con cartas ni con fotos de peluches.

## Hecho con

PyTorch, MobileNetV3 Small, [rembg](https://github.com/danielgatis/rembg) y datos
de [PokeAPI](https://pokeapi.co).

Proyecto de aprendizaje sin ánimo de lucro. Pokémon y sus imágenes pertenecen a
Nintendo, Game Freak y The Pokémon Company.
