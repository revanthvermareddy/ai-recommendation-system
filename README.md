# AI Recommendation System

A real-time AI-powered food recommendation engine using **ChromaDB** for vector search and **Sentence Transformers** for embeddings. Built for food delivery platforms to provide semantic search, combo suggestions, and personalized recommendations.

## Features

| Feature | Description |
|---|---|
| **Vector Embeddings** | Generate semantic embeddings for food items using `all-MiniLM-L6-v2` |
| **Semantic Search** | Search by meaning ("spicy noodles" finds Thai curry) using HNSW index |
| **Metadata Filtering** | Combine vector search with filters (category, cuisine, price, vegetarian, spicy, popularity) |
| **Combo Recommendations** | Mean-embedding approach — learn which items are ordered together and suggest combos |
| **Real-Time Learning** | Record new orders and immediately update recommendations |
| **Personalized Recs** | User taste profiles computed from order history |
| **CRUD Operations** | Add, update, and delete food items dynamically |
| **REST API** | FastAPI server with interactive docs at `/docs` |

## Architecture

```
┌───────────────────────────────────────────────────┐
│                  Client / CLI                     │
├───────────────────────────────────────────────────┤
│              FastAPI REST API                     │
│  /api/food/search   /api/food/recommend           │
│  /api/order/train   /api/user/{id}/recommendations│
├───────────────────────────────────────────────────┤
│          Recommendation Engine                    │
│  ┌──────────────────┐  ┌──────────────────────┐   │
│  │ Sentence         │  │ ChromaDB             │   │
│  │ Transformers     │  │ ┌──────────────────┐ │   │
│  │ (all-MiniLM-L6)  │──│ │ food_items       │ │   │
│  │                  │  │ │ (embeddings +    │ │   │
│  │ Embed queries &  │  │ │  metadata)       │ │   │
│  │ food descriptions│  │ ├──────────────────┤ │   │
│  │                  │  │ │ order_embeddings │ │   │
│  └──────────────────┘  │ │ (mean combos)    │ │   │
│                        │ └──────────────────┘ │   │
│                        └──────────────────────┘   │
└───────────────────────────────────────────────────┘
```

## Quick Start

```bash
# Install dependencies
uv sync

# Run all demos (semantic search, filtering, combos, real-time learning, personalized recs)
uv run main.py

# Interactive search mode
uv run main.py --interactive

# Start FastAPI server (docs at http://localhost:8000/docs)
uv run main.py --server
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/food/search?q=spicy+noodles` | Semantic search with optional filters |
| `POST` | `/api/food/recommend` | Combo recommendations from cart items |
| `POST` | `/api/order/train` | Record order and learn combo pattern |
| `GET` | `/api/food/items` | List all food items |
| `GET` | `/api/food/items/{id}` | Get single food item |
| `POST` | `/api/food/items` | Add new food item |
| `DELETE` | `/api/food/items/{id}` | Delete food item |
| `GET` | `/api/user/{id}/recommendations` | Personalized user recommendations |

## How It Works

1. **Embeddings**: Each food item's name + description is converted to a 384-dimensional vector using `all-MiniLM-L6-v2`
2. **Food Items Collection**: Vectors are stored in ChromaDB with metadata (category, price, cuisine, etc.) enabling combined vector + filter search
3. **Order Training**: When an order is placed, the mean embedding of all items is computed and stored — this captures the "combo pattern"
4. **Recommendations**: When a user has items in their cart, the system finds similar combo patterns and suggests items from those combos
5. **Personalization**: A user's taste profile is the mean of all their historical order embeddings, used to find new items they'd enjoy

## Project Structure

```
├── main.py          # CLI entry point & interactive demos
├── engine.py        # Core recommendation engine (ChromaDB + embeddings)
├── server.py        # FastAPI REST API
├── data.py          # Sample food items & order history
├── pyproject.toml   # Dependencies
└── transcript/      # Reference materials
```