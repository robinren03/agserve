import json
import socket

from client.agent.typings import ChatHistoryItem
from client.agent.typings.status import AgentOutputStatus


class Server:
    def __init__(self, port, workers, host="localhost"):
        self.host = host
        self.port = port
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        while True:
            try:
                self.socket.bind((self.host, self.port))
                break
            except OSError as e:
                self.port += 1
        self.socket.listen(workers + 2)
        self.log = {}
        self.status = {}

    async def start(self, folder, guess_session, decide_session):
        log_file = []
        # print(111)
        client_socket, client_address = self.socket.accept()
        guess_session.sample_task = "Guess one of your enemy's fish's identity in each round. Try to reveal a new fish's identity."
        decide_session.sample_task = "Choose a live fish to use its active skill or normal attack (causing half of attack power as damage) on an enemy fish each round."

        self.last_action = ""
        same_action = False
        self.last_len = 0
        # print(222)
        while True:
            data = client_socket.recv(1000000).decode()
            if data == "":
                self.stop(client_socket)
                break
            elif data.startswith("#[ERROR]"):
                status = int(data[-1])
                self.status[folder] = status
            elif data.startswith("#[UPGRADE][DECIDE]"):
                decide_session.request_promote()
            elif data.startswith("#[UPGRADE][GUESS]"):
                guess_session.request_promote()
            else:
                if data.startswith("GUESS###"):
                    session = guess_session
                    same_action = self.last_action == "guess"
                    self.last_action = "guess"
                    data = data[8:]
                elif data.startswith("DECIDE###"):
                    session = decide_session
                    same_action = self.last_action == "decide"
                    self.last_action = "decide"
                    data= data[9:]
                try:
                    same_action = same_action and len(data) == self.last_len
                    self.last_len = len(data)
                    session.history = json.loads(data)
                    session.history = [ChatHistoryItem(**item) for item in session.history]
                    log_file.append({"role": "user", "content": data})
                    if (len(session.history) == 3):
                        session.go_back()
                        
                    ret = await session.action(reuse_adjuster=0 if same_action else (1 if len(session.history) > 3 else 3))
                    
                    if ret.content is None:
                        self.status[folder] = 3
                        self.send_message(client_socket, "### LLM ERROR EXIT ###")
                        break
                    else:
                        ret = ret.content
                    # print("\n######\n")
                    # print(ret)
                    log_file.append({"role": "agent", "content": ret})
                    # print("sending message")
                    self.send_message(client_socket, ret)
                    # print("message sent")
                except json.decoder.JSONDecodeError:
                    log_file.append({"role": "agent", "content": ""})
                    # print("except sending")
                    self.send_message(client_socket, "")
                    # print("except message sent")
        self.log[folder] = {"log_file":log_file , "openai_tokens": session.get_openai_tokens()}

    def send_message(self, client_socket, message):
        client_socket.sendall(message.encode())

    def stop(self, client_socket):
        client_socket.close()
