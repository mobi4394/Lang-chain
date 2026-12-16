from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict,Annotated


load_dotenv()

model = ChatOpenAI()

#schema
class Review(TypedDict):

    key_themes:  Annotated[List[str], "Write down all the key themes discussed in the review in a list"]
    summary: Annotated[str,"A brief summary of the Review"]
    sentiment :Annotated[Literal["positive", "negative", "neutral"],"The sentiment of the Review either positive, negative or neutral"] 
    pros:Annotated[Optional[List[str]], "Write down all the positive points discussed in the review in a list"]
    cons:Annotated[Optional[List[str]], "Write down all the negative points discussed in the review in a list"]
    name:Annotated[Optional[str],"write the name of the product"]


structured_model = model.with_structured_output(Review)



result = structured_model.invoke("""# Google Pixel 6a Review

The Google Pixel 6a is one of those phones that may not look very impressive on a specification sheet, but once you actually use it, you understand why it became so popular. It offers a clean Android experience, a great camera, good performance, and a compact design without trying to compete directly with expensive flagship phones.

The design is simple but attractive. The camera bar on the back gives the Pixel 6a its distinctive Pixel look, while the smaller 6.1-inch size makes it comfortable to hold and use with one hand. The plastic back doesn't feel as premium as glass, but it also makes the phone lighter and less worrying to use without a case.

The OLED display is another strong point. Colors look good, blacks are deep, and watching videos or browsing social media is enjoyable. The biggest weakness is the 60Hz refresh rate. Compared with newer phones offering 90Hz or 120Hz screens, scrolling on the Pixel 6a doesn't feel quite as smooth.

Performance is surprisingly good for its price. Google's Tensor processor handles everyday tasks easily, including social media, browsing, streaming, multitasking, and photography. It can also handle gaming reasonably well, although demanding games can make the phone warm and aren't its strongest area.

The camera is probably the biggest reason to buy the Pixel 6a. Even though the camera hardware isn't particularly impressive by today's standards, Google's image processing does a fantastic job. Photos usually have good colors, plenty of detail, and excellent dynamic range. Night photography is especially impressive for a phone in this price category.

Battery life is decent rather than amazing. With normal use, you can generally get through a day, but heavy gaming, mobile data, or lots of camera use can drain it faster. Charging is also relatively slow compared with many newer Android phones.

What I like most about the Pixel 6a is how balanced it feels. It doesn't have the fastest charging, the highest refresh-rate display, or the most powerful gaming performance, but it delivers a really good everyday experience. The clean software and camera quality make it feel more expensive than it actually is.

Overall, the Pixel 6a is a **great choice for someone who cares about camera quality, clean Android software, compact size, and reliable everyday performance**. It isn't the best phone for heavy gaming or people who want the latest display and charging technology, but if you can find it at a good price, it's still an enjoyable phone to use.
review by Mobeen Khalid""")

print(type(result))
print(result['summary'])
print(result['sentiment'])