import os

os.makedirs("logs", exist_ok=True)
log_file = open("logs/experiment_log.txt", "w")
def log(msg):
    print(msg)  # console
    log_file.write(msg + "\n")  # file
    log_file.flush()  # force real-time write