import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import type { ReactNode } from "react";

export default function LibraryDialog({
  menu,
  close,
  restoreFocus,
  children,
}: {
  menu: boolean;
  close: () => void;
  restoreFocus: () => void;
  children: ReactNode;
}) {
  return (
    <Dialog.Root
      open
      onOpenChange={(open) => {
        if (!open) close();
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay className="overlay" />
        <Dialog.Content
          className={menu ? "drawer" : "search-modal"}
          aria-describedby={undefined}
          onCloseAutoFocus={(event) => {
            event.preventDefault();
            restoreFocus();
          }}
        >
          <div className="dialog-heading">
            <Dialog.Title>
              {menu ? "ML Reference" : "Search library"}
            </Dialog.Title>
            <Dialog.Close
              className="icon"
              aria-label={menu ? "Close menu" : "Close search"}
            >
              <X size={20} />
            </Dialog.Close>
          </div>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
