"""
FastAPI REST API for the AI recommendation system.

Endpoints:
  - GET  /api/food/search     — Semantic search with filters
  - POST /api/food/recommend  — Combo recommendations from cart
  - POST /api/order/train     — Record an order and learn from it
  - GET  /api/food/items      — List all food items
  - GET  /api/food/items/{id} — Get a single food item
  - POST /api/food/items      — Add a new food item
  - DELETE /api/food/items/{id} — Remove a food item
  - GET  /api/user/{id}/recommendations — Personalized recommendations
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from engine import RecommendationEngine


engine: RecommendationEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = RecommendationEngine()
    engine.load_food_items()
    engine.train_on_orders()
    print("Recommendation engine ready!")
    yield


app = FastAPI(
    title="AI Recommendation System",
    description="Food delivery recommendation engine powered by ChromaDB vector search",
    version="0.1.0",
    lifespan=lifespan,
)


# ── Request / Response Models ───────────────────────────────────

class RecommendRequest(BaseModel):
    cart_item_ids: list[str]
    n_results: int = 5


class OrderRequest(BaseModel):
    order_id: str
    user_id: str
    item_ids: list[str]


class FoodItemRequest(BaseModel):
    id: str
    name: str
    description: str
    category: str
    price: float
    restaurant: str
    cuisine: str
    is_vegetarian: bool = False
    is_spicy: bool = False
    popularity_score: int = 50


# ── Endpoints ───────────────────────────────────────────────────

@app.get("/api/food/search")
def food_search(
    q: str = Query(..., description="Search query"),
    n_results: int = Query(5, ge=1, le=20),
    category: str | None = None,
    cuisine: str | None = None,
    is_vegetarian: bool | None = None,
    is_spicy: bool | None = None,
    max_price: float | None = None,
    min_popularity: int | None = None,
):
    """Semantic search for food items with optional metadata filters."""
    results = engine.search(
        query=q,
        n_results=n_results,
        category=category,
        cuisine=cuisine,
        is_vegetarian=is_vegetarian,
        is_spicy=is_spicy,
        max_price=max_price,
        min_popularity=min_popularity,
    )
    return {"query": q, "results": results, "count": len(results)}


@app.post("/api/food/recommend")
def food_recommend(request: RecommendRequest):
    """Get combo recommendations based on current cart contents."""
    results = engine.recommend(
        cart_item_ids=request.cart_item_ids,
        n_results=request.n_results,
    )
    return {
        "cart": request.cart_item_ids,
        "recommendations": results,
        "count": len(results),
    }


@app.post("/api/order/train")
def order_train(request: OrderRequest):
    """Record an order and immediately learn the combo pattern."""
    result = engine.record_order(
        order_id=request.order_id,
        user_id=request.user_id,
        item_ids=request.item_ids,
    )
    return result


@app.get("/api/food/items")
def list_items():
    """List all food items in the system."""
    items = engine.get_all_items()
    return {"items": items, "count": len(items)}


@app.get("/api/food/items/{item_id}")
def get_item(item_id: str):
    """Get a single food item by ID."""
    item = engine.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Item '{item_id}' not found")
    return item


@app.post("/api/food/items")
def add_item(request: FoodItemRequest):
    """Add a new food item to the system."""
    result = engine.add_food_item(request.model_dump())
    return result


@app.delete("/api/food/items/{item_id}")
def delete_item(item_id: str):
    """Remove a food item from the system."""
    result = engine.delete_food_item(item_id)
    return result


@app.get("/api/user/{user_id}/recommendations")
def user_recommendations(user_id: str, n_results: int = Query(5, ge=1, le=20)):
    """Get personalized recommendations based on a user's order history."""
    results = engine.get_user_recommendations(user_id=user_id, n_results=n_results)
    if not results:
        raise HTTPException(status_code=404, detail=f"No order history found for user '{user_id}'")
    return {"user_id": user_id, "recommendations": results, "count": len(results)}
