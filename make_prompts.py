"""Writes prompts.json: 40 fixed prompts (20 close-up people with head motion/speech, 20 scene-motion without people). Seeds fixed per prompt."""

import json

HUMAN = [
    "close-up of a young woman talking to the camera, head turning slightly left then right, soft window light, shallow depth of field",
    "close-up of an elderly man with a grey beard speaking and nodding, warm indoor light, handheld camera",
    "close-up portrait of a teenage boy laughing and tilting his head back, overcast daylight, 85mm lens",
    "a woman in her thirties speaking to a webcam, small head movements, ring light reflection in her eyes, home office background",
    "close-up of a middle-aged man with glasses explaining something, head moving side to side, neutral studio lighting",
    "close-up of a smiling girl with braids turning her head toward the camera, golden hour sunlight",
    "a news anchor in a suit speaking directly to the camera, subtle head nods, studio background",
    "close-up of an old woman with white hair telling a story, expressive mouth movements, soft lamp light",
    "a young man with a beard talking and gesturing, head tilting, cafe background with blurred lights",
    "close-up of a woman with curly hair singing, eyes closing, head swaying, stage lighting",
    "close-up of a man with dark skin speaking calmly, slow head turn to the left, evening light on his face",
    "a female doctor in a white coat talking to the camera, nodding, bright clinic background",
    "close-up of a child with freckles speaking excitedly, head bobbing, sunny garden behind",
    "a man in a hoodie talking while looking down then up at the camera, cool blue monitor light",
    "close-up of an Asian woman with short hair speaking and smiling, head rotating slowly from profile to frontal",
    "a bald man with a thick mustache speaking to the camera, strong side light, subtle head movement",
    "close-up of a young woman putting on a smile, head turning from three-quarter view to frontal, soft studio light",
    "an elderly woman wearing a headscarf speaking warmly, small nods, kitchen background",
    "close-up of a man in his twenties speaking, then looking away and back at the camera, car interior, daylight",
    "a woman with red hair speaking to the camera with a surprised expression, head moving forward and back, neon sign glow",
]
SCENE = [
    "a drone shot flying forward over a pine forest in morning mist",
    "ocean waves rolling onto a sandy beach at sunset, camera slowly panning right",
    "a river flowing over rocks in a forest, leaves falling, camera tracking along the bank",
    "a busy city crosswalk seen from above, crowds of people crossing in both directions",
    "tall grass swaying in strong wind on a hill, camera moving low through the field",
    "rain falling on a city street at night, car headlights streaking, reflections on wet asphalt",
    "a waterfall in a tropical jungle, camera slowly tilting up from the pool to the top",
    "a train moving through a snowy landscape seen from a parallel road, camera tracking the train",
    "autumn leaves blown across a park path, camera walking forward",
    "a crowded market square, vendors and shoppers moving, camera dollying forward",
    "clouds moving fast over a mountain ridge, time-lapse style, camera static",
    "a boat sailing on a lake, ripples spreading, camera orbiting around the boat",
    "fireworks bursting over a harbour at night, reflection on the water",
    "a field of sunflowers in the wind, camera moving sideways at walking speed",
    "cars driving through a tunnel, camera mounted on the front of a car",
    "a campfire with sparks rising, camera slowly circling",
    "a flock of birds taking off from a lake at dawn, camera panning to follow",
    "a stadium crowd waving and cheering, camera sweeping across the stands",
    "snow falling in a quiet street, camera slowly pushing in toward a lit window",
    "a rushing mountain stream with white water, camera descending along the stream",
]
out = []
for i, t in enumerate(HUMAN, 1):
    out.append({"id": f"h{i:02d}", "group": "human", "prompt": t, "seed": 2000 + i - 1})
for i, t in enumerate(SCENE, 1):
    out.append({"id": f"s{i:02d}", "group": "scene", "prompt": t, "seed": 2020 + i - 1})
assert len(out) == 40 and len({p["seed"] for p in out}) == 40
with open("prompts.json", "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(len(out), "prompts")
