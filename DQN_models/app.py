from flask import Flask, render_template, request
import matplotlib.pyplot as plt
import os

from dqn_model import DQNAgent
from fifo_lru import fifo, lru
import torch

app = Flask(__name__)
UPLOAD_FOLDER = 'static/plots'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load trained model
agent = DQNAgent(state_size=3, action_size=10)  # adjust sizes as per your model
agent.policy_net.load_state_dict(torch.load("final_model.pth", map_location=torch.device('cpu')))
agent.policy_net.eval()

def run_dqn_prediction(pages):
    state = [0, 0, 0]  # example initial state
    reward = 0
    for page in pages:
        action = agent.act(state)
        if action == page:
            reward += 1
        state = [page, state[1]+1, state[2]+1]  # update example
    return reward

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        input_data = request.form['page_sequence']
        page_sequence = list(map(int, input_data.strip().split()))

        dqn_reward = run_dqn_prediction(page_sequence)
        fifo_hits, _ = fifo(page_sequence, capacity=3)
        lru_hits, _ = lru(page_sequence, capacity=3)

        # Plot
        plt.figure(figsize=(6,4))
        methods = ['DQN', 'FIFO', 'LRU']
        values = [dqn_reward, fifo_hits, lru_hits]
        plt.bar(methods, values, color=['skyblue', 'lightgreen', 'salmon'])
        plt.title('Page Replacement Performance')
        plt.ylabel('Total Page Hits')
        plt.savefig(os.path.join(app.config['UPLOAD_FOLDER'], 'performance.png'))
        plt.close()

        return render_template('index.html', graph='plots/performance.png',
                               dqn=dqn_reward, fifo=fifo_hits, lru=lru_hits)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
