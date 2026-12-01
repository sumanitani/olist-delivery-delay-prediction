WITH basket AS (
    SELECT
        i.order_id,
        COUNT(*) AS item_count,
        COUNT(DISTINCT i.seller_id) AS seller_count,
        SUM(i.price) AS basket_price,
        SUM(i.freight_value) AS freight_value,
        SUM(CASE WHEN s.seller_state IS NOT NULL THEN 1 ELSE 0 END) AS known_origins,
        SUM(CASE WHEN s.seller_state = c.customer_state THEN 1 ELSE 0 END) AS same_state_items
    FROM order_items AS i
    JOIN orders AS o ON o.order_id = i.order_id
    LEFT JOIN customers AS c ON c.customer_id = o.customer_id
    LEFT JOIN sellers AS s ON s.seller_id = i.seller_id
    GROUP BY i.order_id
)
SELECT
    o.order_id,
    o.order_status,
    o.order_purchase_timestamp,
    o.order_approved_at,
    o.order_delivered_customer_date,
    o.order_estimated_delivery_date,
    COALESCE(c.customer_state, 'UNKNOWN') AS customer_state,
    COALESCE(b.item_count, 0) AS item_count,
    COALESCE(b.seller_count, 0) AS seller_count,
    b.basket_price,
    b.freight_value,
    CASE WHEN b.known_origins > 0 AND c.customer_state IS NOT NULL
         THEN b.same_state_items * 1.0 / b.known_origins END AS same_state_share
FROM orders AS o
LEFT JOIN customers AS c ON c.customer_id = o.customer_id
LEFT JOIN basket AS b ON b.order_id = o.order_id
