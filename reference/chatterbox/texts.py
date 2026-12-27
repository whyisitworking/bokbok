"""60 texts for the word timing check. Even numbers are for tuning, odd ones for the one test. Of every four,
the first two have pauses to expect, the other two none."""
TEXTS = [
    "When the kettle boils, pour the water slowly over the leaves, and wait.",
    "Take the stairs to the second floor, then knock on the green door.",
    "My sister keeps her bicycle in the hallway all winter.",
    "The bakery on the corner sells warm bread until noon.",
    "Honestly, I had no idea. She never told me about the wedding, and neither did you.",
    "Well, that was unexpected. Shall we try again, or would you rather go home?",
    "Can you help me carry this heavy box up to the attic?",
    "Did anyone remember to water the plants on the balcony this week?",
    "Go past the library, cross the little bridge, and follow the river until you see a red barn.",
    "Leave the motorway at the next exit, turn right at the lights, and park behind the station.",
    "The nurse gave the boy a yellow balloon after his appointment.",
    "Our train leaves from the far platform in about ten minutes.",
    "\"You are late,\" said the captain. \"The ship sailed an hour ago, and it will not come back.\"",
    "\"Nobody lives there,\" the farmer said. \"Not since the flood, at least.\"",
    "I would like a large coffee with milk and a slice of lemon cake please.",
    "We could watch the football at my place if the rain does not stop.",
    "First, wash the rice. Then add the salt, the butter, and two cups of cold water.",
    "Before you begin, check the oil. If the level is low, fill it up to the mark.",
    "She put the letter back in the drawer and locked it with a tiny silver key.",
    "He opened the window because the room smelled of paint and old carpets.",
    "It was raining, of course. It always rained on market day, and still everybody came.",
    "The dog barked twice, sat down, and looked at the empty bowl. Nobody moved.",
    "Why does the moon look so much bigger when it is close to the horizon?",
    "How long does it take to drive from the airport to the old town?",
    "Yes, the shop is open. No, we do not sell umbrellas, but the place next door might.",
    "Sorry, I missed that. Could you say it once more, a little slower this time?",
    "The children built a castle out of wet sand and decorated it with shells and feathers.",
    "A small brown bird has made its nest above the door of the garden shed.",
    "In the morning we swim, in the afternoon we read, and at night we listen to the sea.",
    "By the time the doctor arrived, the fever had gone, and the girl was asking for soup.",
    "Please remember to bring your own towel and a pair of clean shoes.",
    "Just leave the parcel with my neighbour if I am not at home.",
    "Listen carefully. The door will open only once, and you will have very little time.",
    "Stop here. Look at the map, find the church, and tell me which street leads north.",
    "The museum is closed on Mondays but the garden stays open all year.",
    "Most people walk straight past the little gallery without ever looking inside.",
    "Thank you, everyone. Your work this month has been excellent, and the clients have noticed.",
    "Good evening, and welcome aboard. Dinner will be served shortly, so please take your seats.",
    "I think the blue shirt looks much better with those trousers.",
    "They moved the piano into the kitchen so that she could practise while he cooked.",
    "If you hear the alarm, stay calm, leave your bags, and walk to the nearest exit.",
    "Should the engine fail, pull the red lever, count to five, and try the starter again.",
    "The old clock in the hall has been ten minutes slow for as long as I can remember.",
    "Every spring the river rises and covers the lower fields with thick grey mud.",
    "What a day! We lost the tickets, missed the boat, and still had a wonderful time.",
    "Oh no! The cake is burning, the guests are here, and I cannot find the matches.",
    "Tell me what the teacher said about the trip to the mountains.",
    "Ask your brother whether he wants to play chess after supper tonight.",
    "The road was narrow, steep, and covered with ice. We drove on, slowly, without a word.",
    "The forest was dark, silent, and cold. Somewhere behind us, a branch snapped.",
    "The baker and his daughter get up at four and work until the last loaf is sold.",
    "The painter mixed a little white into the green until it matched the colour of the lake.",
    "Some say the treasure is still there, deep under the hill, guarded by nothing but bats. Others laugh, "
    "shake their heads, and order another drink, because they have dug there themselves and found only stones.",
    "For years the two brothers did not speak, although they lived in the same street. Then one winter, "
    "when the snow lay high, the younger one picked up a shovel, crossed the road, and cleared the other's path.",
    "The company wants to build a new bridge that will bring cyclists safely from the southern suburbs to the "
    "centre of the city without a single traffic light on the way.",
    "The scientists hope that the small robot will send back clear pictures of the ocean floor before its "
    "battery runs out somewhere near the end of next month.",
    "Turn around. There is somebody standing by the gate, and I think he is waving at you.",
    "Hurry up. The film starts in five minutes, and we still have to buy popcorn.",
    "Nothing tastes quite as good as fresh tomatoes from your own garden.",
    "Nobody knows exactly who planted the giant oak in front of the town hall.",
]

# Too long to be spoken at once. The second, the ninth and the last two have a sentence of more than 215 characters, and
# that of the very last has no comma.
LONG = [
    "The old lighthouse had not been used for thirty years. Its windows were broken, and the paint had peeled away long "
    "ago. Still, every evening at seven, someone climbed the stairs and lit a small lamp at the top. Nobody in the "
    "village knew who it was. Some said it was a ghost, and others said it was the baker. When I finally asked him, he "
    "only smiled and gave me a warm roll.",
    "When the committee met again in the autumn, after a long summer of letters, phone calls and rather heated "
    "arguments in the newspaper, it turned out that almost everybody had quietly changed their mind about the bridge, "
    "and that nobody wanted to be the first to say so. In the end it was the youngest member who spoke. She said the "
    "town needed the bridge, and the room went silent. Then, one after another, they raised their hands.",
    "Good evening, and welcome to the show! Tonight we have a very special guest. She grew up on a farm, taught herself "
    "to play the piano, and has now sold more than two million records. Can you believe that? I certainly can't! Before "
    "we bring her out, let me remind you that you can send us your questions at any time. We will read the best ones at "
    "the end. And now, please give her a warm welcome!",
    "First, preheat the oven and line a baking tray with paper. Mix the flour, the sugar and a pinch of salt in a large "
    "bowl. Add the butter in small pieces, and rub it in with your fingers until the mixture looks like breadcrumbs. "
    "Now stir in the eggs, one at a time. If the dough is too dry, add a spoonful of milk. Leave it to rest for half an "
    "hour. Then roll it out, cut it into shapes, and bake them until they are golden.",
    "I have something to tell you, and I don't know how to begin. Do you remember the summer we spent by the lake? You "
    "were nine, and you were afraid of the water. Every morning I promised you that I would hold your hand. And every "
    "morning you said, not today. On the last day you jumped in all by yourself. I have never been so proud of anyone "
    "in my whole life. I should have told you then. I am telling you now.",
    "The train to the coast was late again. On the platform a man in a grey coat walked up and down, looking at his "
    "watch. A child was feeding the pigeons. Two students were arguing about a film, and neither of them seemed to have "
    "seen it. I bought a coffee and sat down on the bench. Sometimes waiting is not so bad. You notice things that you "
    "would otherwise miss. When the train finally came, I almost didn't want to get on. But the doors opened, and there "
    "she was, waving at me from the window.",
    "Why do we sleep? It sounds like a simple question, but for a long time nobody could answer it. We know that the "
    "brain does not switch off at night. In fact, some parts of it are busier than during the day. They sort through "
    "what we have learned, keep what matters, and throw away the rest. People who sleep too little forget more, get ill "
    "more often, and make worse decisions. So the next time somebody calls you lazy, tell them that you are working.",
    "No! You can't be serious. After everything we have been through, you want to give up now? Look at me. I know that "
    "it is hard. I know that you are tired. So am I! But we are almost there. One more day, that is all I ask. One more "
    "day, and then we can rest for as long as we like. Please, don't leave me here alone.",
    "My grandmother kept a small notebook in the kitchen, in which she wrote down not only her recipes but also who had "
    "come to dinner, what they had talked about, which of them had asked for more, and, in very small letters at the "
    "bottom of the page, what she had really thought of them. We found it after she died. We laughed until we cried. "
    "Apparently, my father had been far too thin, and my uncle had talked too much. Of me, she had written only one "
    "word. It said, hungry.",
    "Thank you for calling. Your call is important to us. If you would like to change an order, please say change. If you "
    "want to know where your parcel is, please say parcel. For everything else, stay on the line, and one of our "
    "colleagues will be with you shortly. At the moment, the waiting time is about four minutes. Did you know that you "
    "can also find most answers on our website?",
    "It was the quietest morning that anyone could remember. No cars, no birds, not even the wind. Snow had fallen all "
    "night, and it lay on the roofs like a thick white blanket. Anna opened the window and held out her hand. The cold "
    "bit into her fingers. Somewhere far away a dog barked, once, and then it was silent again. She thought of her "
    "brother, who had always loved the snow. He would have been outside already, without a hat, shouting for her to come "
    "down. She closed the window, put on her boots, and went out. The door shut behind her with a soft click. For a "
    "moment she stood still. Then she bent down, made a snowball, and threw it as far as she could.",
    "Let me explain how the game works. Every player gets seven cards, and the rest go into the middle of the table. The "
    "youngest player begins. When it is your turn, you may ask anyone for a card, but only if you already have one of the "
    "same kind. If they have it, they must give it to you, and you may ask again. If they don't, you take one from the "
    "middle, and your turn is over. Whoever has four of a kind puts them on the table. The game ends when all the cards "
    "are gone. It sounds easy, doesn't it? Wait until you play against my sister. She never forgets a card, she never "
    "smiles, and she has not lost since she was six years old.",
    "Well, my neighbour told me yesterday that he is going to sell his old boat and buy a small house in the mountains "
    "because he is tired of getting up before dawn to go fishing with his brother every single Saturday morning. I could "
    "hardly believe it. He has loved that boat for as long as I have known him! But when I asked him whether he would miss "
    "the sea, he only shrugged and said that the mountains have lakes, too.",
    "On the last evening of the festival the old clockmaker who had repaired every watch in the town for nearly fifty years "
    "climbed slowly up the narrow stairs of the tower with a lamp in one hand and a small wooden box in the other because "
    "he wanted to hear the great bell one more time before it was taken down and melted. Nobody had asked him to come. He "
    "sat down beside the bell and waited. At midnight it rang, and he smiled.",
]
