"""
Core recommendation engine using ChromaDB for vector search.

- Food items collection with embeddings for semantic search
- Order embeddings collection for learning combo patterns
- Vector similarity search with metadata filtering
- Mean embedding calculation for combo recommendations
"""

import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer

from data import FOOD_ITEMS, SAMPLE_ORDERS


class RecommendationEngine:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", db_path: str = "./chroma_db"):
        """Initialize the engine with an embedding model and ChromaDB."""
        print("Loading embedding model...")
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=db_path)

        # Two collections:
        # 1. food_items — individual menu items with embeddings
        # 2. order_embeddings — mean embeddings of combo orders
        self.food_collection = self.client.get_or_create_collection(
            name="food_items",
            metadata={"hnsw:space": "cosine"},
        )
        self.order_collection = self.client.get_or_create_collection(
            name="order_embeddings",
            metadata={"hnsw:space": "cosine"},
        )
        # In-memory lookup for food items
        self._food_lookup: dict[str, dict] = {}

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def _embed_single(self, text: str) -> list[float]:
        return self._embed([text])[0]

    # ── Data Ingestion ──────────────────────────────────────────────

    def load_food_items(self, items: list[dict] | None = None):
        """Load food items into ChromaDB with their embeddings and metadata."""
        items = items or FOOD_ITEMS
        if self.food_collection.count() >= len(items):
            print(f"Food items already loaded ({self.food_collection.count()} items)")
            for item in items:
                self._food_lookup[item["id"]] = item
            return

        ids, documents, metadatas = [], [], []
        for item in items:
            self._food_lookup[item["id"]] = item
            ids.append(item["id"])
            documents.append(f"{item['name']}. {item['description']}")
            metadatas.append({
                "name": item["name"],
                "category": item["category"],
                "price": item["price"],
                "restaurant": item["restaurant"],
                "cuisine": item["cuisine"],
                "is_vegetarian": item["is_vegetarian"],
                "is_spicy": item["is_spicy"],
                "popularity_score": item["popularity_score"],
            })

        print(f"Generating embeddings for {len(ids)} food items...")
        embeddings = self._embed(documents)

        self.food_collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"Loaded {len(ids)} food items into ChromaDB")

    def train_on_orders(self, orders: list[dict] | None = None):
        """
        Learn combo patterns from order history.
        For each order, calculate the mean embedding of all items
        and store it in the order_embeddings collection.
        (Used by the /api/order/train endpoint)
        """
        orders = orders or SAMPLE_ORDERS
        if self.order_collection.count() >= len(orders):
            print(f"Orders already trained ({self.order_collection.count()} orders)")
            return

        ids, embeddings, metadatas, documents = [], [], [], []

        for order in orders:
            item_ids = order["items"]
            # Get embeddings of all items in this order
            result = self.food_collection.get(ids=item_ids, include=["embeddings"])
            if result["embeddings"] is None or len(result["embeddings"]) == 0:
                continue

            # Calculate mean embedding — represents the combo pattern
            item_embeddings = np.array(result["embeddings"])
            mean_embedding = np.mean(item_embeddings, axis=0).tolist()

            item_names = [self._food_lookup[iid]["name"] for iid in item_ids if iid in self._food_lookup]

            ids.append(order["order_id"])
            embeddings.append(mean_embedding)
            documents.append(f"Combo: {', '.join(item_names)}")
            metadatas.append({
                "user_id": order["user_id"],
                "item_ids": ",".join(item_ids),
                "item_count": len(item_ids),
            })

        if ids:
            self.order_collection.upsert(
                ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents,
            )
            print(f"Trained on {len(ids)} orders")

    # ── Semantic Search (/api/food/search) ─────────────────────────

    def search(
        self,
        query: str,
        n_results: int = 5,
        category: str | None = None,
        cuisine: str | None = None,
        is_vegetarian: bool | None = None,
        is_spicy: bool | None = None,
        max_price: float | None = None,
        min_popularity: int | None = None,
    ) -> list[dict]:
        """
        Semantic search on food items with optional metadata filters.
        Combines vector search with metadata filters.
        """
        query_embedding = self._embed_single(query)

        # Build ChromaDB where filter
        where_clauses = []
        if category:
            where_clauses.append({"category": category})
        if cuisine:
            where_clauses.append({"cuisine": cuisine})
        if is_vegetarian is not None:
            where_clauses.append({"is_vegetarian": is_vegetarian})
        if is_spicy is not None:
            where_clauses.append({"is_spicy": is_spicy})
        if max_price is not None:
            where_clauses.append({"price": {"$lte": max_price}})
        if min_popularity is not None:
            where_clauses.append({"popularity_score": {"$gte": min_popularity}})

        where = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        results = self.food_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        items = []
        for i in range(len(results["ids"][0])):
            item_id = results["ids"][0][i]
            metadata = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            items.append({
                "id": item_id,
                "name": metadata["name"],
                "category": metadata["category"],
                "price": metadata["price"],
                "restaurant": metadata["restaurant"],
                "cuisine": metadata["cuisine"],
                "similarity_score": round(1 - distance, 4),
                "is_vegetarian": metadata["is_vegetarian"],
                "is_spicy": metadata["is_spicy"],
                "popularity_score": metadata["popularity_score"],
            })
        return items

    # ── Combo Recommendations (/api/food/recommend) ────────────────

    def recommend(self, cart_item_ids: list[str], n_results: int = 5) -> list[dict]:
        """
        Recommend items based on current cart contents.
        Searches order_embeddings for similar combo patterns,
        then suggests items from those combos that aren't already in the cart.

        """
        # Get embeddings for cart items
        result = self.food_collection.get(ids=cart_item_ids, include=["embeddings"])
        if result["embeddings"] is None or len(result["embeddings"]) == 0:
            return []

        # Calculate mean embedding of current cart
        cart_embeddings = np.array(result["embeddings"])
        cart_mean = np.mean(cart_embeddings, axis=0).tolist()

        # Search order_embeddings for similar combo patterns
        similar_orders = self.order_collection.query(
            query_embeddings=[cart_mean],
            n_results=10,
            include=["metadatas", "distances"],
        )

        # Extract recommended item IDs from similar combos
        recommended_ids: dict[str, float] = {}
        for i in range(len(similar_orders["ids"][0])):
            order_meta = similar_orders["metadatas"][0][i]
            distance = similar_orders["distances"][0][i]
            similarity = 1 - distance
            item_ids = order_meta["item_ids"].split(",")
            for item_id in item_ids:
                if item_id not in cart_item_ids and item_id not in recommended_ids:
                    recommended_ids[item_id] = similarity

        # Sort by similarity and take top N
        sorted_recs = sorted(recommended_ids.items(), key=lambda x: x[1], reverse=True)[:n_results]

        recommendations = []
        for item_id, score in sorted_recs:
            if item_id in self._food_lookup:
                item = self._food_lookup[item_id]
                recommendations.append({
                    "id": item_id,
                    "name": item["name"],
                    "category": item["category"],
                    "price": item["price"],
                    "restaurant": item["restaurant"],
                    "cuisine": item["cuisine"],
                    "recommendation_score": round(score, 4),
                })
        return recommendations

    # ── Record New Order (real-time learning) ───────────────────────

    def record_order(self, order_id: str, user_id: str, item_ids: list[str]) -> dict:
        """
        Record a new order and learn from it immediately.
        Updates the order_embeddings collection so future
        recommendations reflect this new combo pattern.

        """
        result = self.food_collection.get(ids=item_ids, include=["embeddings"])
        if result["embeddings"] is None or len(result["embeddings"]) == 0:
            return {"error": "No items found"}

        item_embeddings = np.array(result["embeddings"])
        mean_embedding = np.mean(item_embeddings, axis=0).tolist()

        item_names = [self._food_lookup[iid]["name"] for iid in item_ids if iid in self._food_lookup]

        self.order_collection.upsert(
            ids=[order_id],
            embeddings=[mean_embedding],
            documents=[f"Combo: {', '.join(item_names)}"],
            metadatas=[{
                "user_id": user_id,
                "item_ids": ",".join(item_ids),
                "item_count": len(item_ids),
            }],
        )

        # Update popularity scores for ordered items
        for item_id in item_ids:
            if item_id in self._food_lookup:
                self._food_lookup[item_id]["popularity_score"] = min(
                    100, self._food_lookup[item_id]["popularity_score"] + 1
                )
                self.food_collection.update(
                    ids=[item_id],
                    metadatas=[{"popularity_score": self._food_lookup[item_id]["popularity_score"]}],
                )

        return {
            "order_id": order_id,
            "items": item_names,
            "status": "recorded",
            "message": "Order learned — recommendations updated immediately",
        }

    # ── CRUD Operations ─────────────────────────────────────────────

    def add_food_item(self, item: dict) -> dict:
        """Add a new food item to the system."""
        self._food_lookup[item["id"]] = item
        doc = f"{item['name']}. {item['description']}"
        embedding = self._embed_single(doc)

        self.food_collection.upsert(
            ids=[item["id"]],
            documents=[doc],
            embeddings=[embedding],
            metadatas=[{
                "name": item["name"],
                "category": item["category"],
                "price": item["price"],
                "restaurant": item["restaurant"],
                "cuisine": item["cuisine"],
                "is_vegetarian": item["is_vegetarian"],
                "is_spicy": item["is_spicy"],
                "popularity_score": item["popularity_score"],
            }],
        )
        return {"status": "added", "id": item["id"], "name": item["name"]}

    def delete_food_item(self, item_id: str) -> dict:
        """Remove a food item from the system."""
        self.food_collection.delete(ids=[item_id])
        self._food_lookup.pop(item_id, None)
        return {"status": "deleted", "id": item_id}

    def get_all_items(self) -> list[dict]:
        """Return all food items."""
        return list(self._food_lookup.values())

    def get_item(self, item_id: str) -> dict | None:
        """Return a single food item by ID."""
        return self._food_lookup.get(item_id)

    # ── Personalized Recommendations ────────────────────────────────

    def get_user_recommendations(self, user_id: str, n_results: int = 5) -> list[dict]:
        """
        Get personalized recommendations for a user based on their order history.
        Finds the user's past orders, computes their taste profile (mean of all
        their order embeddings), and finds food items similar to that profile.
        """
        # Find all orders by this user
        all_orders = self.order_collection.get(
            where={"user_id": user_id},
            include=["embeddings", "metadatas"],
        )
        if all_orders["embeddings"] is None or len(all_orders["embeddings"]) == 0:
            return []

        # Compute user taste profile
        user_embeddings = np.array(all_orders["embeddings"])
        taste_profile = np.mean(user_embeddings, axis=0).tolist()

        # Find food items similar to the user's taste profile
        results = self.food_collection.query(
            query_embeddings=[taste_profile],
            n_results=n_results + 10,  # fetch extra to filter out already-ordered items
            include=["metadatas", "distances"],
        )

        # Collect items already ordered by this user
        ordered_item_ids = set()
        for meta in all_orders["metadatas"]:
            ordered_item_ids.update(meta["item_ids"].split(","))

        recommendations = []
        for i in range(len(results["ids"][0])):
            item_id = results["ids"][0][i]
            if item_id in ordered_item_ids:
                continue
            metadata = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            recommendations.append({
                "id": item_id,
                "name": metadata["name"],
                "category": metadata["category"],
                "price": metadata["price"],
                "restaurant": metadata["restaurant"],
                "cuisine": metadata["cuisine"],
                "similarity_score": round(1 - distance, 4),
            })
            if len(recommendations) >= n_results:
                break

        return recommendations

    def reset(self):
        """Delete all collections and start fresh."""
        self.client.delete_collection("food_items")
        self.client.delete_collection("order_embeddings")
        self.food_collection = self.client.get_or_create_collection(
            name="food_items", metadata={"hnsw:space": "cosine"},
        )
        self.order_collection = self.client.get_or_create_collection(
            name="order_embeddings", metadata={"hnsw:space": "cosine"},
        )
        self._food_lookup.clear()
        print("All data reset")
