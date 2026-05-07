from nodes import graph
from langchain_core.messages import HumanMessage
app=graph.compile()
sessions={}
from flask import Flask,request,jsonify
from flask_cors import CORS

app_flask=Flask(__name__)
CORS(app_flask)
@app_flask.route("/")
def index():
    return open("index.html").read()
@app_flask.route("/chat",methods=["POST"])
def chat():
    global sessions
    data=request.json
    session_id=data["session_id"]
    if session_id not in sessions:
        sessions[session_id]={"messages":[],"tool":"","args":[],"scores":{},"memory":{},"question":0}
    sessions[session_id]["messages"].append(HumanMessage(content=data["message"]))
    sessions[session_id]=app.invoke(sessions[session_id])
    return jsonify({
        "response":sessions[session_id]["messages"][-1].content,
        "memory":sessions[session_id]["memory"],
        "scores":sessions[session_id]["scores"],
        "question":sessions[session_id]["question"]
    })
if __name__=="__main__":
    app_flask.run(debug=True)