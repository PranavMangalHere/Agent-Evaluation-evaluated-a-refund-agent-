from pydantic import BaseModel, Field

class Answer(BaseModel):
    answer:str = Field(description='the answer that is needed for the user question')
    conversation:bool = Field(description='This is an indicator to know if the conversation should still continue or not. It the agent has made the decision about the refund this should'\
                              'false if the conversation still need more talk then it is true')

class PurchaseItem(BaseModel):
    name:str = Field(description='name of the item purchased')
    