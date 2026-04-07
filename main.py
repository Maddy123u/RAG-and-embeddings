def main():
    docs = {"Index":[0,1,2,3,4,5,6,7,8,9],
        "context":["Machine learning is a good way for making predictions","It learns from labeled datas","There are three types of machine learning",
        "That are supervised,Unsupervised,Reinforcement learning","Supervised learning learns from labeled data",
        "Unsupervised learning learns from unlabeled datas","Reinforcement learning groups data points","AI is a subset of mahine learning",
        "AI makes human work easy","But,AI also impacts humans by job cut for humans"]}
    import pandas as pd,numpy as np
    df = pd.DataFrame(docs)

    from sentence_transformers import SentenceTransformer as st
    model = st("all-MiniLM-L6-v2")

    def embeds(text_input):
        embed = model.encode(text_input)
        return embed

    que1 = "The cat is playing with a ball"
    res1 = embeds(que1)
    print(res1,res1.shape)


    doc_query = embeds(df['context'])
    print(doc_query)

    que2 = "what is Machine learning?"
    res2 = embeds([que2])
    print(res2)


    from sklearn.metrics.pairwise import cosine_similarity as cs
    ans = cs(doc_query,res2)
    print(f"Similarity between two queries is {ans[0]}")
    


if __name__ == "__main__":
    main()
