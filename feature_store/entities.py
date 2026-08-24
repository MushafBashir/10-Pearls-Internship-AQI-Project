"""
entities.py
============
Feast Entity definition for the Karachi AQI Forecasting project.

This is a single-location time series (Karachi only) - there is no natural
multi-instance entity like "user_id" or "store_id" here. Feast still requires an
entity join key to identify which row's feature values belong to which entity for
both the offline point-in-time join and the online key-value store, so we use a
constant join key "location_id" = "karachi". If this project were extended to
multiple cities, each city would simply get its own location_id value and every
function in feast_utils.py would work unchanged.
"""
from feast import Entity
from feast.value_type import ValueType

karachi_location = Entity(
    name="location_id",
    join_keys=["location_id"],
    value_type=ValueType.STRING,   # explicit - avoids a Feast deprecation warning in
                                    # newer versions where value_type will become mandatory
    description="Fixed location identifier for the Karachi AQI forecasting site "
                 "(24.8607 N, 67.0011 E). Constant single value: 'karachi'.",
)
