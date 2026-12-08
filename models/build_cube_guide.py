"""Technical mounting diagram; reference orientations, not a print-at-scale sheet."""
from pathlib import Path
import cv2
from PIL import Image, ImageDraw, ImageFont


def main():
    root=Path(__file__).resolve().parents[1]
    font_path=Path('C:/Windows/Fonts/YuGothM.ttc')
    font=lambda size:ImageFont.truetype(str(font_path),size)
    image=Image.new('RGB',(1500,1060),'white');draw=ImageDraw.Draw(image)
    draw.text((35,20),'完成した治具のマーカー配置（左用／右用）',font=font(36),fill='#15334a')
    draw.text((35,80),'正面＝レールの溝と反対側の面。正面を見てレールが上。模様は左右反転しない。',font=font(23),fill='black')
    labels=['正面','右側面','左側面','背面（溝側）','底面']
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for row,start in enumerate((11,21)):
        y=150+row*340
        draw.text((35,y),'左 Joy-Con' if row==0 else '右 Joy-Con（治具は反転）',font=font(27),fill='#15334a')
        for col,label in enumerate(labels):
            x=40+col*290;top=y+55
            draw.text((x,top),f'{label}   ID {start+[3,1,2,4,0][col]}',font=font(23),fill='black')
            marker=cv2.aruco.generateImageMarker(dictionary,start+[3,1,2,4,0][col],150)
            plate=Image.new('RGB',(180,180),'white');plate.paste(Image.fromarray(marker).convert('RGB'),(15,15))
            image.paste(plate,(x+45,top+40));draw.rectangle((x+45,top+40,x+225,top+220),outline='#697c89',width=2)
            draw.line((x+245,top+150,x+245,top+100),fill='#0088aa',width=4)
            draw.polygon([(x+245,top+90),(x+238,top+104),(x+252,top+104)],fill='#0088aa')
            draw.text((x+20,top+228),'↑ レール側' if col in (0,3) else '↑ 正面 ID14/24 側',font=font(22),fill='#0088aa')
    draw.text((35,855),'各30mm台座を30.2mm角のくぼみ中央に固定。黒枠は25mm。',font=font(26),fill='black')
    draw.text((35,905),'画像は貼り付け方向の見本です（印刷用実寸ではありません）。上面には貼りません。',font=font(23),fill='black')
    draw.text((35,952),'自動初期化：底面11/21をカメラへ向け、両方1秒静止。原点はキューブ中心。',font=font(23),fill='black')
    image.save(root/'docs/images/cube_mounting_guide.png')


if __name__=='__main__':main()
