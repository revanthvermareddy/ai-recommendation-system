"""
Interactive demo showcasing all features of the AI recommendation engine.

Features demonstrated:
  1. Vector embeddings & semantic search
  2. Metadata filtering (category, cuisine, price, spicy, vegetarian)
  3. Combo recommendations from cart (mean embedding approach)
  4. Real-time order learning
  5. Personalized user recommendations
  6. CRUD operations
"""

import sys

from engine import RecommendationEngine


def print_divider(title: str = ""):
    print(f"\n{'='*60}")
    if title:
        print(f"  {title}")
        print(f"{'='*60}")


def print_results(items: list[dict], label: str = "Results"):
    if not items:
        print(f"  No {label.lower()} found.")
        return
    print(f"\n  {label} ({len(items)}):")
    for i, item in enumerate(items, 1):
        score = item.get("similarity_score") or item.get("recommendation_score", "")
        score_str = f" (score: {score})" if score else ""
        price = f"${item['price']}" if 'price' in item else ""
        print(f"  {i}. {item['name']} — {item.get('category', '')} | {item.get('cuisine', '')} | {price}{score_str}")


def demo_semantic_search(engine: RecommendationEngine):
    """Demo 1: Semantic search — searching by meaning, not keywords."""
    print_divider("DEMO 1: Semantic Search (Vector Embeddings)")
    print("  Searching by meaning, not just keywords.\n")

    queries = [
        "spicy noodles",
        "something sweet for dessert",
        "healthy vegetarian appetizer",
        "creamy Italian food",
        "Japanese comfort food",
    ]
    for query in queries:
        print(f'  🔍 Query: "{query}"')
        results = engine.search(query, n_results=3)
        print_results(results, "Matches")
        print()


def demo_filtered_search(engine: RecommendationEngine):
    """Demo 2: Vector search combined with metadata filters."""
    print_divider("DEMO 2: Vector Search + Metadata Filters")

    print('  🔍 "delicious curry" — vegetarian only:')
    results = engine.search("delicious curry", n_results=3, is_vegetarian=True)
    print_results(results, "Vegetarian curries")

    print('\n  🔍 "noodles" — max price $14:')
    results = engine.search("noodles", n_results=3, max_price=14.0)
    print_results(results, "Affordable noodles")

    print('\n  🔍 "appetizer" — spicy, Thai cuisine:')
    results = engine.search("appetizer", n_results=3, is_spicy=True, cuisine="Thai")
    print_results(results, "Spicy Thai appetizers")

    print('\n  🔍 "pizza" — popularity ≥ 90:')
    results = engine.search("pizza", n_results=3, min_popularity=90)
    print_results(results, "Popular pizzas")


def demo_combo_recommendations(engine: RecommendationEngine):
    """Demo 3: Combo recommendations based on cart contents."""
    print_divider("DEMO 3: Combo Recommendations (Cart → Suggestions)")
    print("  Using mean embeddings of past orders to suggest combos.\n")

    carts = [
        (["burger_classic"], "Classic Cheeseburger"),
        (["pizza_margherita"], "Margherita Pizza"),
        (["butter_chicken"], "Butter Chicken"),
        (["sushi_salmon"], "Salmon Nigiri Set"),
        (["pad_thai", "spring_rolls"], "Pad Thai + Spring Rolls"),
    ]
    for cart_ids, label in carts:
        print(f"  🛒 Cart: {label}")
        recs = engine.recommend(cart_ids, n_results=3)
        print_results(recs, "Suggested additions")
        print()


def demo_realtime_learning(engine: RecommendationEngine):
    """Demo 4: Record a new order and see recommendations update."""
    print_divider("DEMO 4: Real-Time Learning (Order → Immediate Update)")

    print("  Before new order — recommendations for cart [Margherita Pizza]:")
    recs_before = engine.recommend(["pizza_margherita"], n_results=3)
    print_results(recs_before, "Before")

    print("\n  📦 Recording new order: Margherita Pizza + Tom Yum Soup + Mango Sticky Rice")
    result = engine.record_order(
        order_id="ord_demo_rt",
        user_id="user_demo",
        item_ids=["pizza_margherita", "tom_yum", "mango_sticky_rice"],
    )
    print(f"  → {result['message']}")

    print("\n  After new order — recommendations for cart [Margherita Pizza]:")
    recs_after = engine.recommend(["pizza_margherita"], n_results=3)
    print_results(recs_after, "After")


def demo_personalized(engine: RecommendationEngine):
    """Demo 5: User-level personalized recommendations."""
    print_divider("DEMO 5: Personalized Recommendations (User Taste Profile)")

    for user_id in ["user_1", "user_4", "user_5"]:
        print(f"\n  👤 {user_id}:")
        recs = engine.get_user_recommendations(user_id, n_results=4)
        print_results(recs, "Recommended for you")


def demo_crud(engine: RecommendationEngine):
    """Demo 6: CRUD — add and delete items dynamically."""
    print_divider("DEMO 6: CRUD Operations")

    new_item = {
        "id": "taco_fish",
        "name": "Baja Fish Tacos",
        "description": "Crispy beer-battered fish tacos with cabbage slaw, lime crema, and fresh salsa verde",
        "category": "tacos",
        "price": 13.49,
        "restaurant": "Taco Fiesta",
        "cuisine": "Mexican",
        "is_vegetarian": False,
        "is_spicy": True,
        "popularity_score": 75,
    }
    print(f"  ➕ Adding: {new_item['name']}")
    engine.add_food_item(new_item)

    print('  🔍 Searching "Mexican street food":')
    results = engine.search("Mexican street food", n_results=3)
    print_results(results, "Matches")

    print(f"\n  🗑️  Deleting: {new_item['name']}")
    engine.delete_food_item("taco_fish")
    print("  Done.\n")


def interactive_mode(engine: RecommendationEngine):
    """Interactive search REPL."""
    print_divider("INTERACTIVE MODE")
    print("  Type a search query, or 'quit' to exit.\n")

    while True:
        try:
            query = input("  🔍 Search: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query or query.lower() in ("quit", "exit", "q"):
            break
        results = engine.search(query, n_results=5)
        print_results(results, "Results")
        print()


def main():
    print_divider("AI Recommendation System — ChromaDB + Sentence Transformers")
    print("  A food delivery recommendation engine powered by vector search\n")

    engine = RecommendationEngine()

    print("  Loading food items and training on order history...")
    engine.load_food_items()
    engine.train_on_orders()
    print("  ✅ Ready!\n")

    if "--interactive" in sys.argv:
        interactive_mode(engine)
        return

    if "--server" in sys.argv:
        import uvicorn
        print("  Starting FastAPI server on http://localhost:8000")
        print("  API docs at http://localhost:8000/docs\n")
        uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
        return

    # Run all demos
    demo_semantic_search(engine)
    demo_filtered_search(engine)
    demo_combo_recommendations(engine)
    demo_realtime_learning(engine)
    demo_personalized(engine)
    demo_crud(engine)

    print_divider("ALL DEMOS COMPLETE")
    print("  Run 'uv run main.py --interactive' for interactive search")
    print("  Run 'uv run main.py --server' to start the FastAPI server")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
