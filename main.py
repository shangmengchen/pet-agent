import argparse
import threading

from core.app import Pet
from core.config import load_config
from core.registry import create
from core.speaker import Speaker
from workflows import log_loop, motion_watcher, voice_loop


def chat_console(pet: Pet) -> None:
    print("文字对话模式，Ctrl+C 或输入 exit 退出。")
    while True:
        try:
            text = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("exit", "quit"):
            break
        if text:
            print(f"{pet.config['persona']['name']}> {pet.agent.chat(text)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="边缘宠物 Agent")
    parser.add_argument("--config", default="config/dev.yaml")
    parser.add_argument("--once", action="store_true", help="只生成一条日志后退出")
    parser.add_argument("--chat", action="store_true", help="控制台文字对话（不开摄像头）")
    parser.add_argument("--say", metavar="文本", help="用 TTS 播报一句话后退出")
    parser.add_argument("--ui", action="store_true", help="打开宠物窗口，并启动常驻任务")
    args = parser.parse_args()

    pet = Pet(load_config(args.config))
    if args.ui and not pet.speaker:
        pet.speaker = Speaker(create("tts", {"type": "print"}), None, pet.conversation_active)
    stop = threading.Event()
    threads: list[threading.Thread] = []
    try:
        if args.say:
            if not pet.speaker:
                print("配置里没有 voice.tts，无法播报。")
                return
            pet.speaker.say(args.say, urgent=True)
            return
        if args.chat:
            chat_console(pet)
            return
        if args.once:
            log_loop.run(pet, stop, once=True)
            return

        threads = [threading.Thread(target=log_loop.run, args=(pet, stop), daemon=True)]
        if pet.config.get("watcher", {}).get("triggers"):
            threads.append(threading.Thread(target=motion_watcher.run, args=(pet, stop), daemon=True))
        if pet.config.get("voice", {}).get("enabled"):
            threads.append(threading.Thread(target=voice_loop.run, args=(pet, stop), daemon=True))
        for t in threads:
            t.start()
        if args.ui:
            from ui.pet_window import PetWindow

            PetWindow(pet, stop.set, pet.config.get("ui")).run()
            return
        while not stop.wait(1):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for thread in threads:
            thread.join()
        pet.close()


if __name__ == "__main__":
    main()
