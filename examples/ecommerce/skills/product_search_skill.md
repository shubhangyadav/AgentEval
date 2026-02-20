# Product Search Skill

## When to Use search_products
Use search_products when the user wants to BROWSE or EXPLORE options:
- Keywords: "show me", "find", "search for", "browse", "look for"
- User provides filtering criteria (price, brand, color, size, category)
- User wants to see multiple options

## When NOT to Use search_products
- User asks about a SPECIFIC product by name/ID → use get_product_details
- User wants to check stock → use check_inventory
- User wants to purchase → use add_to_cart

## Parameter Extraction Rules

### Brand Recognition
Extract brand as a SEPARATE parameter, never inside query:
  ✅ "Nike running shoes" → {brand: "Nike", query: "running", category: "shoes"}
  ❌ NOT {query: "Nike running shoes"}
Known brands: Nike, Adidas, Apple, Samsung, Sony, Microsoft, Puma, New Balance

### Color Normalization
Normalize to canonical color names:
  "dark blue" → "navy"
  "light blue" → "light blue"
  All others: use as-is

### Price Range Extraction
  "under $X"        → max_price: X
  "over $X"         → min_price: X
  "between $X and $Y" → min_price: X, max_price: Y
  "around $X"       → min_price: X*0.8, max_price: X*1.2

### Category Inference
  "shoes", "sneakers", "boots"    → category: "shoes"
  "headphones", "earbuds", "earphones" → category: "headphones"
  "laptop", "notebook", "computer" → category: "laptops"
  "phone", "smartphone"           → category: "phones"