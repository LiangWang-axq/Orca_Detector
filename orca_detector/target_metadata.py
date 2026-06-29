# -*- coding: utf-8 -*-

import copy
import json
from pathlib import Path


DEFAULT_CONFIG = {
    "default_type": "fish",
    "target_types": {
        "fish": "鱼类目标",
        "vessel": "船只目标",
        "submarine": "潜艇目标",
        "equipment": "水下设备",
        "background": "背景噪声",
        "other": "其他目标",
    },
    "classes": {},
}


class TargetMetadata(object):
    def __init__(self, config_path=None):
        config = copy.deepcopy(DEFAULT_CONFIG)

        if config_path is not None:
            path = Path(config_path)
            if path.exists():
                with path.open("r", encoding="utf-8") as config_file:
                    loaded_config = json.load(config_file)
                config.update(
                    {
                        key: value
                        for key, value in loaded_config.items()
                        if key != "target_types"
                    }
                )
                config["target_types"] = {
                    **DEFAULT_CONFIG["target_types"],
                    **loaded_config.get("target_types", {}),
                }

        self.config = config

    def resolve(self, label):
        class_config = self.config.get("classes", {}).get(label, {})
        if not isinstance(class_config, dict):
            class_config = {}

        target_type = class_config.get("target_type", self.config["default_type"])

        return {
            "label": label,
            "display_name": class_config.get("display_name", label),
            "target_type": target_type,
            "target_type_name": self.config["target_types"].get(target_type, target_type),
            "enabled": class_config.get("enabled", True),
        }

    def resolve_many(self, labels):
        return [self.resolve(label) for label in labels]
