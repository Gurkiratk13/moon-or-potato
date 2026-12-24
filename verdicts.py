"""The messages shown in the demo. One is picked at random each time."""

# Shown when the model says Moon
MOON = [
    "The Moon! 384,000 km away and still not returning anyone's calls.",
    "It's the Moon. It has been there for 4.5 billion years, and it is not impressed.",
    "Confirmed: the Moon. Responsible for the tides, and for about half of your camera roll.",
    "The Moon. It's always shown us the same face, which is honestly very consistent of it.",
    "Moon detected. Please do not attempt to mash it.",
    "That's the Moon. No butter required.",
    "Lunar identity confirmed. The craters have spoken.",
    "It's the Moon. A rock that decided to become famous.",
    "The Moon. Technically just a very far away, very gray potato. But no.",
    "Moon. 100% cheese-free, despite the rumors.",
]

# Shown when the model says potato
POTATO = [
    "The prophecy was true: it is a potato. Fetch the butter.",
    "Potato confirmed. It has never orbited anything, and it never will.",
    "That's a potato. Not a celestial body, unless you count the oven.",
    "It's a potato. About 80% water, 100% potato.",
    "Potato detected. The Moon is relieved.",
    "A potato. Humble, lumpy, and somehow still beloved.",
    "Potato. It has eyes, but it's not watching you. Probably.",
    "Verdict: potato. Astronomers have been notified (they're not interested).",
    "This is a potato. Its dreams of space travel end here.",
    "Potato. Crater-shaped dents do not make you the Moon, buddy.",
]

# Shown when the model is less than 80% confident
NOT_SURE = [
    "Moon? Potato? The model needs a moment.",
    "The model is staring at this one very hard.",
    "Unclear. Could be a Moon, could be a potato that believes in itself.",
    "The jury is out, and the jury is a neural network.",
]

# An extra line shown under the result when the blur score is very low
VERY_BLURRY = [
    "This photo is so blurry it has achieved potato status.",
    "At this level of blur, the Moon and a potato are legally the same object.",
    "Blur level: ambitious potato.",
    "The model would like you to hold the camera still.",
]
