# Copyright (c) 2026 Lida
"""世界づくり。build(world) → World（parts・height・update・sky・notes）、places.get(名前, 時刻) → 場所の一式"""
from .scene import World, build
from .places import PLACES, SKIES, get as place
from .items import describe
